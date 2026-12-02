"""OpenAI SDK client pointed at the ChatGPT subscription (Codex) endpoint."""

from __future__ import annotations

from collections.abc import AsyncIterator
from functools import partial
from typing import Any

from homeassistant.core import HomeAssistant
from homeassistant.exceptions import HomeAssistantError
from homeassistant.helpers.httpx_client import get_async_client
import openai

from .auth import TokenManager, account_headers
from .const import CODEX_BASE_URL, ORIGINATOR

REQUEST_TIMEOUT = 30.0


class CodexClient:
    """Streams Responses API events using the subscription login."""

    def __init__(self, hass: HomeAssistant, tokens: TokenManager, version: str) -> None:
        """Initialize."""
        self._hass = hass
        self._tokens = tokens
        self._version = version
        self._client: openai.AsyncOpenAI | None = None
        self._client_token: str | None = None

    async def _get_client(self, force_refresh: bool = False) -> openai.AsyncOpenAI:
        token = await self._tokens.async_get_access_token(force_refresh)
        if self._client is None or token != self._client_token:
            # Building the client touches the filesystem (certificates), so not in the loop.
            self._client = await self._hass.async_add_executor_job(
                partial(
                    openai.AsyncOpenAI,
                    api_key=token,
                    base_url=CODEX_BASE_URL,
                    http_client=get_async_client(self._hass),
                    max_retries=0,
                    timeout=REQUEST_TIMEOUT,
                    default_headers={
                        "originator": ORIGINATOR,
                        "User-Agent": f"{ORIGINATOR}/{self._version}",
                        **account_headers(token),
                    },
                )
            )
            self._client_token = token
        return self._client

    async def stream(self, **kwargs: Any) -> AsyncIterator[Any]:
        """Yield Responses stream events. The endpoint needs stream=True and store=False."""
        client = await self._get_client()
        try:
            stream = await client.responses.create(stream=True, store=False, **kwargs)
        except openai.AuthenticationError:
            # Token revoked early: refresh once and retry.
            client = await self._get_client(force_refresh=True)
            try:
                stream = await client.responses.create(stream=True, store=False, **kwargs)
            except openai.OpenAIError as err:
                raise HomeAssistantError(f"ChatGPT request failed: {err}") from err
        except openai.RateLimitError as err:
            raise HomeAssistantError("ChatGPT subscription limit reached") from err
        except openai.OpenAIError as err:
            raise HomeAssistantError(f"ChatGPT request failed: {err}") from err
        try:
            async for event in stream:
                yield event
        except openai.OpenAIError as err:
            raise HomeAssistantError(f"ChatGPT stream failed: {err}") from err
