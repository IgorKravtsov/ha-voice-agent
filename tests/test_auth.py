"""Token helpers and refresh."""

from __future__ import annotations

from homeassistant.core import HomeAssistant
from homeassistant.exceptions import ConfigEntryAuthFailed
import pytest
from pytest_homeassistant_custom_component.common import MockConfigEntry
from pytest_homeassistant_custom_component.test_util.aiohttp import AiohttpClientMocker

from custom_components.voice_agent.auth import (
    TOKEN_URL,
    TokenManager,
    account_email,
    account_headers,
    account_id,
    jwt_claims,
)
from custom_components.voice_agent.const import CONF_ACCESS_TOKEN, CONF_REFRESH_TOKEN

from .conftest import make_jwt


def test_claims() -> None:
    token = make_jwt()
    assert account_id(token) == "acct-123"
    assert account_email(token) == "me@example.com"
    assert account_headers(token) == {"ChatGPT-Account-ID": "acct-123"}
    assert jwt_claims("garbage") == {}
    assert account_headers("garbage") == {}


async def test_fresh_token_is_reused(
    hass: HomeAssistant, aioclient_mock: AiohttpClientMocker, config_entry: MockConfigEntry
) -> None:
    config_entry.add_to_hass(hass)
    token = await TokenManager(hass, config_entry).async_get_access_token()
    assert token == config_entry.data[CONF_ACCESS_TOKEN]
    assert aioclient_mock.call_count == 0


async def test_expiring_token_is_refreshed_and_stored(
    hass: HomeAssistant, aioclient_mock: AiohttpClientMocker
) -> None:
    entry = MockConfigEntry(
        domain="voice_agent",
        data={CONF_ACCESS_TOKEN: make_jwt(exp_in=60), CONF_REFRESH_TOKEN: "old"},
    )
    entry.add_to_hass(hass)
    new = make_jwt()
    aioclient_mock.post(TOKEN_URL, json={"access_token": new, "refresh_token": "rotated"})
    assert await TokenManager(hass, entry).async_get_access_token() == new
    assert entry.data == {CONF_ACCESS_TOKEN: new, CONF_REFRESH_TOKEN: "rotated"}
    assert aioclient_mock.mock_calls[0][2] == {
        "grant_type": "refresh_token",
        "refresh_token": "old",
        "client_id": "app_EMoamEEZ73f0CkXaXp7hrann",
    }


async def test_dead_refresh_token_asks_for_reauth(
    hass: HomeAssistant, aioclient_mock: AiohttpClientMocker
) -> None:
    entry = MockConfigEntry(
        domain="voice_agent",
        data={CONF_ACCESS_TOKEN: make_jwt(exp_in=-10), CONF_REFRESH_TOKEN: "old"},
    )
    entry.add_to_hass(hass)
    aioclient_mock.post(TOKEN_URL, status=401, json={"error": "invalid_grant"})
    with pytest.raises(ConfigEntryAuthFailed):
        await TokenManager(hass, entry).async_get_access_token()
