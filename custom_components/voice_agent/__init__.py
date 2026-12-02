"""Voice Agent: a fast Home Assistant conversation agent on a ChatGPT subscription."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

from homeassistant.config_entries import ConfigEntry
from homeassistant.const import Platform
from homeassistant.core import HomeAssistant
from homeassistant.exceptions import ConfigEntryError, ConfigEntryNotReady
from homeassistant.loader import async_get_integration
from homeassistant.util.yaml import load_yaml
import voluptuous as vol

from .auth import CodexConnectionError, TokenManager
from .client import CodexClient
from .const import COMMANDS_FILE, DOMAIN, LOGGER
from .journal import Journal
from .router import Router, load_commands

PLATFORMS = [Platform.CONVERSATION]


@dataclass
class VoiceAgentData:
    """Runtime objects shared by the platform."""

    client: CodexClient
    router: Router
    journal: Journal


type VoiceAgentConfigEntry = ConfigEntry[VoiceAgentData]


def _read_commands(path: Path) -> Any:
    return load_yaml(path) if path.exists() else None


async def async_load_router(hass: HomeAssistant) -> Router:
    """Router with the defaults plus <config>/voice_agent_commands.yaml."""
    path = Path(hass.config.path(COMMANDS_FILE))
    try:
        raw = await hass.async_add_executor_job(_read_commands, path)
        commands = load_commands(raw)
    except (OSError, ValueError, vol.Invalid) as err:
        raise ConfigEntryError(f"{path.name}: {err}") from err
    LOGGER.debug("Router commands: %s", [c.id for c in commands])
    return Router(commands)


async def async_setup_entry(hass: HomeAssistant, entry: VoiceAgentConfigEntry) -> bool:
    """Set up from a config entry."""
    tokens = TokenManager(hass, entry)
    try:
        await tokens.async_get_access_token()
    except CodexConnectionError as err:
        raise ConfigEntryNotReady(str(err)) from err
    integration = await async_get_integration(hass, DOMAIN)
    entry.runtime_data = VoiceAgentData(
        client=CodexClient(hass, tokens, str(integration.version)),
        router=await async_load_router(hass),
        journal=Journal(hass),
    )
    await hass.config_entries.async_forward_entry_setups(entry, PLATFORMS)
    entry.async_on_unload(entry.add_update_listener(_async_options_updated))
    return True


async def _async_options_updated(hass: HomeAssistant, entry: VoiceAgentConfigEntry) -> None:
    """Options are read per request; only the router commands need a reload."""
    try:
        entry.runtime_data.router = await async_load_router(hass)
    except ConfigEntryError as err:
        LOGGER.error("Keeping the previous router commands: %s", err)


async def async_unload_entry(hass: HomeAssistant, entry: VoiceAgentConfigEntry) -> bool:
    """Unload."""
    return await hass.config_entries.async_unload_platforms(entry, PLATFORMS)
