"""Fixtures for Voice Agent tests."""

from __future__ import annotations

import base64
import json
import time
from typing import Any

from homeassistant.core import HomeAssistant
from homeassistant.setup import async_setup_component
import pytest
from pytest_homeassistant_custom_component.common import MockConfigEntry

from custom_components.voice_agent.const import CONF_ACCESS_TOKEN, CONF_REFRESH_TOKEN, DOMAIN

ACCOUNT = "acct-123"


def make_jwt(exp_in: float = 3600, account: str = ACCOUNT, email: str = "me@example.com") -> str:
    """An unsigned JWT shaped like a ChatGPT access token."""

    def b64(data: dict[str, Any]) -> str:
        return base64.urlsafe_b64encode(json.dumps(data).encode()).decode().rstrip("=")

    payload = {
        "exp": int(time.time() + exp_in),
        "https://api.openai.com/auth": {"chatgpt_account_id": account},
        "https://api.openai.com/profile": {"email": email},
    }
    return f"{b64({'alg': 'none'})}.{b64(payload)}.sig"


@pytest.fixture(autouse=True)
def auto_enable_custom_integrations(enable_custom_integrations: None) -> None:
    """Load custom_components in every test."""


@pytest.fixture(autouse=True)
async def core(hass: HomeAssistant) -> None:
    """The homeassistant component holds the exposed-entities store conversation needs."""
    assert await async_setup_component(hass, "homeassistant", {})


@pytest.fixture
def config_entry() -> MockConfigEntry:
    """A signed-in entry."""
    return MockConfigEntry(
        domain=DOMAIN,
        title="ChatGPT (me@example.com)",
        unique_id=ACCOUNT,
        data={CONF_ACCESS_TOKEN: make_jwt(), CONF_REFRESH_TOKEN: "refresh-1"},
    )


async def setup_entry(hass: HomeAssistant, entry: MockConfigEntry) -> None:
    """Add and set up an entry."""
    if hass.config_entries.async_get_entry(entry.entry_id) is None:
        entry.add_to_hass(hass)
    assert await hass.config_entries.async_setup(entry.entry_id)
    await hass.async_block_till_done()
