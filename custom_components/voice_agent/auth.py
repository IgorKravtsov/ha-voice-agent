"""Sign-in with a ChatGPT subscription (device code) and token refresh."""

from __future__ import annotations

import asyncio
import base64
from dataclasses import dataclass
import json
import time
from typing import Any

import aiohttp
from homeassistant.config_entries import ConfigEntry
from homeassistant.core import HomeAssistant
from homeassistant.exceptions import ConfigEntryAuthFailed, HomeAssistantError
from homeassistant.helpers.aiohttp_client import async_get_clientsession

from .const import (
    AUTH_ISSUER,
    CONF_ACCESS_TOKEN,
    CONF_REFRESH_TOKEN,
    JWT_AUTH_CLAIM,
    JWT_PROFILE_CLAIM,
    LOGGER,
    LOGIN_TIMEOUT,
    OAUTH_CLIENT_ID,
    REFRESH_MARGIN,
)

TOKEN_URL = f"{AUTH_ISSUER}/oauth/token"
USERCODE_URL = f"{AUTH_ISSUER}/api/accounts/deviceauth/usercode"
DEVICE_TOKEN_URL = f"{AUTH_ISSUER}/api/accounts/deviceauth/token"
VERIFICATION_URL = f"{AUTH_ISSUER}/codex/device"
REDIRECT_URI = f"{AUTH_ISSUER}/deviceauth/callback"
TIMEOUT = aiohttp.ClientTimeout(total=20)


class CodexAuthError(HomeAssistantError):
    """Sign-in or refresh failed and needs a new sign-in."""


class CodexConnectionError(HomeAssistantError):
    """The auth server could not be reached."""


@dataclass(frozen=True)
class DeviceCode:
    """A pending device-code sign-in."""

    user_code: str
    device_auth_id: str
    interval: float
    verification_url: str = VERIFICATION_URL


def jwt_claims(token: str) -> dict[str, Any]:
    """Return a JWT's payload without verifying it, or {}."""
    try:
        payload = token.split(".")[1]
        data = json.loads(base64.urlsafe_b64decode(payload + "=" * (-len(payload) % 4)))
    except (IndexError, ValueError):
        return {}
    return data if isinstance(data, dict) else {}


def token_expiry(token: str) -> float | None:
    """Return the token's expiry as a Unix time."""
    exp = jwt_claims(token).get("exp")
    return float(exp) if isinstance(exp, (int, float)) else None


def account_id(token: str) -> str | None:
    """Return the ChatGPT account id in the token."""
    value = jwt_claims(token).get(JWT_AUTH_CLAIM, {}).get("chatgpt_account_id")
    return value if isinstance(value, str) and value else None


def account_email(token: str) -> str | None:
    """Return the e-mail in the token, if any."""
    claims = jwt_claims(token)
    value = claims.get(JWT_PROFILE_CLAIM, {}).get("email") or claims.get("email")
    return value if isinstance(value, str) and value else None


def account_headers(token: str) -> dict[str, str]:
    """Workspace headers the Codex backend expects next to the bearer token."""
    auth = jwt_claims(token).get(JWT_AUTH_CLAIM, {})
    headers: dict[str, str] = {}
    if isinstance(acct := auth.get("chatgpt_account_id"), str) and acct:
        headers["ChatGPT-Account-ID"] = acct
    residency = auth.get("chatgpt_data_residency") or auth.get("chatgpt_compute_residency")
    if isinstance(residency, str) and residency.strip():
        headers["x-openai-internal-codex-residency"] = residency.strip()
    return headers


async def _post(
    session: aiohttp.ClientSession, url: str, **kwargs: Any
) -> tuple[int, dict[str, Any]]:
    try:
        async with session.post(url, timeout=TIMEOUT, **kwargs) as resp:
            try:
                body = await resp.json(content_type=None)
            except ValueError:
                body = {}
            return resp.status, body if isinstance(body, dict) else {}
    except (aiohttp.ClientError, TimeoutError) as err:
        raise CodexConnectionError(f"{url}: {err}") from err


async def request_device_code(session: aiohttp.ClientSession) -> DeviceCode:
    """Start a device-code sign-in."""
    status, body = await _post(session, USERCODE_URL, json={"client_id": OAUTH_CLIENT_ID})
    user_code = body.get("user_code") or body.get("usercode")
    if status != 200 or not user_code or not body.get("device_auth_id"):
        raise CodexAuthError(f"device code request failed: HTTP {status}")
    try:
        interval = max(1.0, float(body.get("interval", 5)))
    except (TypeError, ValueError):
        interval = 5.0
    return DeviceCode(user_code=user_code, device_auth_id=body["device_auth_id"], interval=interval)


async def poll_device_code(
    session: aiohttp.ClientSession, device: DeviceCode
) -> dict[str, Any] | None:
    """Poll once. Returns the authorization payload, or None while pending."""
    status, body = await _post(
        session,
        DEVICE_TOKEN_URL,
        json={"device_auth_id": device.device_auth_id, "user_code": device.user_code},
    )
    if status in (403, 404):
        return None
    if status != 200:
        raise CodexAuthError(f"device code poll failed: HTTP {status}")
    return body


async def exchange_code(session: aiohttp.ClientSession, code: dict[str, Any]) -> dict[str, str]:
    """Exchange the device authorization for tokens."""
    if not code.get("authorization_code") or not code.get("code_verifier"):
        raise CodexAuthError("device authorization is missing its code")
    status, body = await _post(
        session,
        TOKEN_URL,
        data={
            "grant_type": "authorization_code",
            "code": code["authorization_code"],
            "redirect_uri": REDIRECT_URI,
            "client_id": OAUTH_CLIENT_ID,
            "code_verifier": code["code_verifier"],
        },
    )
    return _tokens(status, body, None)


async def wait_for_login(session: aiohttp.ClientSession, device: DeviceCode) -> dict[str, str]:
    """Poll until the user approves the code, then return tokens."""
    deadline = time.monotonic() + LOGIN_TIMEOUT
    while time.monotonic() < deadline:
        try:
            code = await poll_device_code(session, device)
        except CodexConnectionError:
            code = None  # A network blip must not end a 15-minute sign-in.
        if code is not None:
            return await exchange_code(session, code)
        await asyncio.sleep(device.interval)
    raise CodexAuthError("sign-in timed out")


async def refresh_tokens(session: aiohttp.ClientSession, refresh_token: str) -> dict[str, str]:
    """Get a new access token. Raises CodexAuthError when the refresh token is dead."""
    status, body = await _post(
        session,
        TOKEN_URL,
        data={
            "grant_type": "refresh_token",
            "refresh_token": refresh_token,
            "client_id": OAUTH_CLIENT_ID,
        },
    )
    if status >= 500 or status == 429:
        raise CodexConnectionError(f"token refresh failed: HTTP {status}")
    return _tokens(status, body, refresh_token)


def _tokens(status: int, body: dict[str, Any], old_refresh: str | None) -> dict[str, str]:
    access = body.get("access_token")
    if status != 200 or not isinstance(access, str) or not access:
        raise CodexAuthError(f"token request failed: HTTP {status}")
    refresh = body.get("refresh_token") or old_refresh
    if not isinstance(refresh, str) or not refresh:
        raise CodexAuthError("token response has no refresh token")
    return {CONF_ACCESS_TOKEN: access, CONF_REFRESH_TOKEN: refresh}


class TokenManager:
    """Keeps a fresh access token and stores rotated tokens in the config entry."""

    def __init__(self, hass: HomeAssistant, entry: ConfigEntry) -> None:
        """Initialize."""
        self._hass = hass
        self._entry = entry
        self._lock = asyncio.Lock()

    @property
    def access_token(self) -> str:
        """The current access token, possibly expired."""
        return self._entry.data[CONF_ACCESS_TOKEN]

    async def async_get_access_token(self, force_refresh: bool = False) -> str:
        """Return a token valid for at least REFRESH_MARGIN seconds."""
        async with self._lock:
            token = self.access_token
            exp = token_expiry(token)
            if not force_refresh and exp is not None and exp - time.time() > REFRESH_MARGIN:
                return token
            LOGGER.debug("Refreshing ChatGPT access token")
            try:
                tokens = await refresh_tokens(
                    async_get_clientsession(self._hass), self._entry.data[CONF_REFRESH_TOKEN]
                )
            except CodexAuthError as err:
                raise ConfigEntryAuthFailed(str(err)) from err
            self._hass.config_entries.async_update_entry(
                self._entry, data={**self._entry.data, **tokens}
            )
            return tokens[CONF_ACCESS_TOKEN]
