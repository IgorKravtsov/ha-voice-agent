"""Config flow tests: device-code sign-in, reauth, options."""

from __future__ import annotations

import asyncio
from collections.abc import Generator
from unittest.mock import patch

from homeassistant import config_entries
from homeassistant.core import HomeAssistant
from homeassistant.data_entry_flow import FlowResultType
import pytest
from pytest_homeassistant_custom_component.common import MockConfigEntry
from pytest_homeassistant_custom_component.test_util.aiohttp import AiohttpClientMocker

from custom_components.voice_agent.auth import DEVICE_TOKEN_URL, TOKEN_URL, USERCODE_URL
from custom_components.voice_agent.const import (
    CONF_ACCESS_TOKEN,
    CONF_MODEL,
    CONF_REFRESH_TOKEN,
    DOMAIN,
)

from .conftest import make_jwt

ACCESS = make_jwt()


@pytest.fixture(autouse=True)
def gate() -> Generator[asyncio.Event]:
    """Hold the sign-in poll until the test releases it, so the progress step is visible."""
    from custom_components.voice_agent import auth

    event = asyncio.Event()
    real = auth.wait_for_login

    async def gated(session, device):  # type: ignore[no-untyped-def]
        await event.wait()
        return await real(session, device)

    with patch("custom_components.voice_agent.config_flow.wait_for_login", gated):
        yield event


def mock_login(aioclient_mock: AiohttpClientMocker, access: str = ACCESS) -> None:
    aioclient_mock.post(
        USERCODE_URL, json={"device_auth_id": "dev-1", "user_code": "ABCD-1234", "interval": "1"}
    )
    aioclient_mock.post(
        DEVICE_TOKEN_URL,
        json={"authorization_code": "code-1", "code_verifier": "ver-1", "code_challenge": "c"},
    )
    aioclient_mock.post(TOKEN_URL, json={"access_token": access, "refresh_token": "refresh-1"})


async def _run_to_progress_done(hass: HomeAssistant, flow_id: str, gate: asyncio.Event) -> dict:
    gate.set()
    await hass.async_block_till_done()
    return await hass.config_entries.flow.async_configure(flow_id)


async def test_device_code_login(
    gate: asyncio.Event, hass: HomeAssistant, aioclient_mock: AiohttpClientMocker
) -> None:
    mock_login(aioclient_mock)
    with patch("custom_components.voice_agent.async_setup_entry", return_value=True):
        result = await hass.config_entries.flow.async_init(
            DOMAIN, context={"source": config_entries.SOURCE_USER}
        )
        assert result["type"] is FlowResultType.SHOW_PROGRESS
        assert result["description_placeholders"]["code"] == "ABCD-1234"
        result = await _run_to_progress_done(hass, result["flow_id"], gate)
        assert result["type"] is FlowResultType.CREATE_ENTRY
    assert result["title"] == "ChatGPT (me@example.com)"
    assert result["data"] == {CONF_ACCESS_TOKEN: ACCESS, CONF_REFRESH_TOKEN: "refresh-1"}
    assert result["result"].unique_id == "acct-123"
    token_call = aioclient_mock.mock_calls[-1]
    assert token_call[2]["grant_type"] == "authorization_code"
    assert token_call[2]["code_verifier"] == "ver-1"


async def test_login_rejected(
    gate: asyncio.Event, hass: HomeAssistant, aioclient_mock: AiohttpClientMocker
) -> None:
    aioclient_mock.post(USERCODE_URL, json={"device_auth_id": "d", "user_code": "C", "interval": 1})
    aioclient_mock.post(DEVICE_TOKEN_URL, status=500)
    result = await hass.config_entries.flow.async_init(
        DOMAIN, context={"source": config_entries.SOURCE_USER}
    )
    result = await _run_to_progress_done(hass, result["flow_id"], gate)
    assert result["type"] is FlowResultType.ABORT
    assert result["reason"] == "login_failed"


async def test_cannot_connect(hass: HomeAssistant, aioclient_mock: AiohttpClientMocker) -> None:
    aioclient_mock.post(USERCODE_URL, exc=TimeoutError)
    result = await hass.config_entries.flow.async_init(
        DOMAIN, context={"source": config_entries.SOURCE_USER}
    )
    assert result["type"] is FlowResultType.ABORT
    assert result["reason"] == "cannot_connect"


async def test_already_configured(
    gate: asyncio.Event,
    hass: HomeAssistant,
    aioclient_mock: AiohttpClientMocker,
    config_entry: MockConfigEntry,
) -> None:
    config_entry.add_to_hass(hass)
    mock_login(aioclient_mock)
    result = await hass.config_entries.flow.async_init(
        DOMAIN, context={"source": config_entries.SOURCE_USER}
    )
    result = await _run_to_progress_done(hass, result["flow_id"], gate)
    assert result["type"] is FlowResultType.ABORT
    assert result["reason"] == "already_configured"


async def test_reauth(
    gate: asyncio.Event,
    hass: HomeAssistant,
    aioclient_mock: AiohttpClientMocker,
    config_entry: MockConfigEntry,
) -> None:
    config_entry.add_to_hass(hass)
    new_access = make_jwt(exp_in=7200)
    mock_login(aioclient_mock, new_access)
    with patch("custom_components.voice_agent.async_setup_entry", return_value=True):
        result = await config_entry.start_reauth_flow(hass)
        assert result["step_id"] == "reauth_confirm"
        result = await hass.config_entries.flow.async_configure(result["flow_id"], {})
        assert result["type"] is FlowResultType.SHOW_PROGRESS
        result = await _run_to_progress_done(hass, result["flow_id"], gate)
    assert result["type"] is FlowResultType.ABORT
    assert result["reason"] == "reauth_successful"
    assert config_entry.data[CONF_ACCESS_TOKEN] == new_access


async def test_reauth_wrong_account(
    gate: asyncio.Event,
    hass: HomeAssistant,
    aioclient_mock: AiohttpClientMocker,
    config_entry: MockConfigEntry,
) -> None:
    config_entry.add_to_hass(hass)
    mock_login(aioclient_mock, make_jwt(account="someone-else"))
    result = await config_entry.start_reauth_flow(hass)
    result = await hass.config_entries.flow.async_configure(result["flow_id"], {})
    result = await _run_to_progress_done(hass, result["flow_id"], gate)
    assert result["type"] is FlowResultType.ABORT
    assert result["reason"] == "wrong_account"


async def test_options(hass: HomeAssistant, config_entry: MockConfigEntry) -> None:
    config_entry.add_to_hass(hass)
    with patch("custom_components.voice_agent.async_setup_entry", return_value=True):
        result = await hass.config_entries.options.async_init(config_entry.entry_id)
        assert result["type"] is FlowResultType.FORM
        result = await hass.config_entries.options.async_configure(
            result["flow_id"],
            {
                "model": "gpt-6.1-sol",
                "reasoning_effort": "medium",
                "prompt": "x",
                "router": False,
                "router_threshold": 0.7,
                "router_margin": 0.1,
                "single_pass": False,
                "live_state": False,
                "max_history": 5,
            },
        )
    assert result["type"] is FlowResultType.CREATE_ENTRY
    assert config_entry.options[CONF_MODEL] == "gpt-6.1-sol"
