"""Config flow: sign in with ChatGPT by device code; options tune speed."""

from __future__ import annotations

import asyncio
from collections.abc import Mapping
from typing import Any

from homeassistant.config_entries import (
    SOURCE_REAUTH,
    ConfigEntry,
    ConfigFlow,
    ConfigFlowResult,
    OptionsFlow,
)
from homeassistant.const import CONF_PROMPT
from homeassistant.core import callback
from homeassistant.helpers.aiohttp_client import async_get_clientsession
from homeassistant.helpers.selector import (
    BooleanSelector,
    NumberSelector,
    NumberSelectorConfig,
    NumberSelectorMode,
    SelectSelector,
    SelectSelectorConfig,
    SelectSelectorMode,
    TemplateSelector,
    TextSelector,
)
import voluptuous as vol

from .auth import (
    CodexAuthError,
    CodexConnectionError,
    DeviceCode,
    account_email,
    account_id,
    request_device_code,
    wait_for_login,
)
from .const import (
    CONF_ACCESS_TOKEN,
    CONF_LIVE_STATE,
    CONF_MAX_HISTORY,
    CONF_MODEL,
    CONF_REASONING_EFFORT,
    CONF_ROUTER,
    CONF_ROUTER_MARGIN,
    CONF_ROUTER_THRESHOLD,
    CONF_SINGLE_PASS,
    DEFAULT_LIVE_STATE,
    DEFAULT_MAX_HISTORY,
    DEFAULT_MODEL,
    DEFAULT_PROMPT,
    DEFAULT_REASONING_EFFORT,
    DEFAULT_ROUTER,
    DEFAULT_ROUTER_MARGIN,
    DEFAULT_ROUTER_THRESHOLD,
    DEFAULT_SINGLE_PASS,
    DOMAIN,
    LOGGER,
    REASONING_EFFORTS,
)


class VoiceAgentConfigFlow(ConfigFlow, domain=DOMAIN):
    """Sign in with a ChatGPT subscription."""

    VERSION = 1

    def __init__(self) -> None:
        """Initialize."""
        self._device: DeviceCode | None = None
        self._login: asyncio.Task[dict[str, str]] | None = None
        self._tokens: dict[str, str] | None = None
        self._error = "login_failed"

    @callback
    def async_remove(self) -> None:
        """Stop polling when the dialog is closed."""
        if self._login is not None and not self._login.done():
            self._login.cancel()

    async def async_step_user(self, user_input: dict[str, Any] | None = None) -> ConfigFlowResult:
        """Start sign-in."""
        return await self.async_step_login()

    async def async_step_reauth(self, entry_data: Mapping[str, Any]) -> ConfigFlowResult:
        """The refresh token stopped working."""
        return await self.async_step_reauth_confirm()

    async def async_step_reauth_confirm(
        self, user_input: dict[str, Any] | None = None
    ) -> ConfigFlowResult:
        """Ask before starting a new sign-in."""
        if user_input is None:
            return self.async_show_form(step_id="reauth_confirm")
        return await self.async_step_login()

    async def async_step_login(self, user_input: dict[str, Any] | None = None) -> ConfigFlowResult:
        """Show the code and wait until the user approves it."""
        if self._login is None:
            session = async_get_clientsession(self.hass)
            try:
                self._device = await request_device_code(session)
            except CodexConnectionError:
                return self.async_abort(reason="cannot_connect")
            except CodexAuthError:
                return self.async_abort(reason="login_failed")
            self._login = self.hass.async_create_task(wait_for_login(session, self._device))
        if not self._login.done():
            assert self._device is not None
            return self.async_show_progress(
                step_id="login",
                progress_action="wait_for_login",
                description_placeholders={
                    "url": self._device.verification_url,
                    "code": self._device.user_code,
                },
                progress_task=self._login,
            )
        try:
            self._tokens = self._login.result()
        except (CodexAuthError, CodexConnectionError) as err:
            LOGGER.warning("ChatGPT sign-in failed: %s", err)
            self._error = "login_failed"
            return self.async_show_progress_done(next_step_id="failed")
        return self.async_show_progress_done(next_step_id="finish")

    async def async_step_failed(self, user_input: dict[str, Any] | None = None) -> ConfigFlowResult:
        """Sign-in did not complete."""
        return self.async_abort(reason=self._error)

    async def async_step_finish(self, user_input: dict[str, Any] | None = None) -> ConfigFlowResult:
        """Create or update the entry."""
        assert self._tokens is not None
        token = self._tokens[CONF_ACCESS_TOKEN]
        await self.async_set_unique_id(account_id(token) or "chatgpt")
        if self.source == SOURCE_REAUTH:
            self._abort_if_unique_id_mismatch(reason="wrong_account")
            return self.async_update_reload_and_abort(
                self._get_reauth_entry(), data_updates=self._tokens
            )
        self._abort_if_unique_id_configured()
        return self.async_create_entry(
            title=f"ChatGPT ({account_email(token)})" if account_email(token) else "ChatGPT",
            data=self._tokens,
        )

    @staticmethod
    @callback
    def async_get_options_flow(config_entry: ConfigEntry) -> OptionsFlow:
        """Options."""
        return VoiceAgentOptionsFlow()


class VoiceAgentOptionsFlow(OptionsFlow):
    """Model and speed settings."""

    async def async_step_init(self, user_input: dict[str, Any] | None = None) -> ConfigFlowResult:
        """Edit options."""
        if user_input is not None:
            return self.async_create_entry(data=user_input)
        o = self.config_entry.options
        schema = vol.Schema(
            {
                vol.Required(CONF_MODEL, default=o.get(CONF_MODEL, DEFAULT_MODEL)): TextSelector(),
                vol.Required(
                    CONF_REASONING_EFFORT,
                    default=o.get(CONF_REASONING_EFFORT, DEFAULT_REASONING_EFFORT),
                ): SelectSelector(
                    SelectSelectorConfig(
                        options=REASONING_EFFORTS,
                        mode=SelectSelectorMode.DROPDOWN,
                        translation_key=CONF_REASONING_EFFORT,
                    )
                ),
                vol.Required(
                    CONF_PROMPT, default=o.get(CONF_PROMPT, DEFAULT_PROMPT)
                ): TemplateSelector(),
                vol.Required(CONF_ROUTER, default=o.get(CONF_ROUTER, DEFAULT_ROUTER)): (
                    BooleanSelector()
                ),
                vol.Required(
                    CONF_ROUTER_THRESHOLD,
                    default=o.get(CONF_ROUTER_THRESHOLD, DEFAULT_ROUTER_THRESHOLD),
                ): NumberSelector(
                    NumberSelectorConfig(min=0.3, max=1, step=0.01, mode=NumberSelectorMode.BOX)
                ),
                vol.Required(
                    CONF_ROUTER_MARGIN, default=o.get(CONF_ROUTER_MARGIN, DEFAULT_ROUTER_MARGIN)
                ): NumberSelector(
                    NumberSelectorConfig(min=0, max=0.5, step=0.01, mode=NumberSelectorMode.BOX)
                ),
                vol.Required(
                    CONF_SINGLE_PASS, default=o.get(CONF_SINGLE_PASS, DEFAULT_SINGLE_PASS)
                ): BooleanSelector(),
                vol.Required(
                    CONF_LIVE_STATE, default=o.get(CONF_LIVE_STATE, DEFAULT_LIVE_STATE)
                ): BooleanSelector(),
                vol.Required(
                    CONF_MAX_HISTORY, default=o.get(CONF_MAX_HISTORY, DEFAULT_MAX_HISTORY)
                ): NumberSelector(
                    NumberSelectorConfig(min=1, max=50, step=1, mode=NumberSelectorMode.BOX)
                ),
            }
        )
        return self.async_show_form(step_id="init", data_schema=schema)
