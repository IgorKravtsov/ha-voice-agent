"""The Voice Agent conversation entity: router first, then the LLM."""

from __future__ import annotations

from dataclasses import dataclass
import time
from typing import Any, Literal

from homeassistant.components import conversation
from homeassistant.components.homeassistant.exposed_entities import async_should_expose
from homeassistant.components.homeassistant.llm import async_get_exposed_entities
from homeassistant.const import CONF_PROMPT, STATE_UNAVAILABLE, STATE_UNKNOWN
from homeassistant.core import HomeAssistant
from homeassistant.exceptions import HomeAssistantError
from homeassistant.helpers import (
    area_registry as ar,
    device_registry as dr,
    entity_registry as er,
    intent,
    llm,
)
from homeassistant.helpers.entity_platform import AddConfigEntryEntitiesCallback

from . import VoiceAgentConfigEntry
from .const import (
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
    MAX_TOOL_ITERATIONS,
    PENDING_TTL,
)
from .llm_stream import format_tool, to_input, transform_stream, trim_history
from .router import AreaHit, Command, find_area, is_compound, words
from .timing import Timings

PARALLEL_UPDATES = 0
ASK_AREA = "В какой комнате?"
ASSISTANT = conversation.DOMAIN


async def async_setup_entry(
    hass: HomeAssistant,
    entry: VoiceAgentConfigEntry,
    async_add_entities: AddConfigEntryEntitiesCallback,
) -> None:
    """Add the agent."""
    async_add_entities([VoiceAgentEntity(entry)])


@dataclass
class Pending:
    """A router command waiting for the user to name the room."""

    command: Command
    expires: float


class VoiceAgentEntity(conversation.ConversationEntity, conversation.AbstractConversationAgent):
    """Conversation agent backed by the ChatGPT subscription."""

    _attr_has_entity_name = True
    _attr_name = None
    _attr_supports_streaming = True
    _attr_supported_features = conversation.ConversationEntityFeature.CONTROL

    def __init__(self, entry: VoiceAgentConfigEntry) -> None:
        """Initialize."""
        self.entry = entry
        self._attr_unique_id = entry.entry_id
        self._attr_device_info = dr.DeviceInfo(
            identifiers={(DOMAIN, entry.entry_id)},
            name=entry.title,
            manufacturer="OpenAI",
            model="ChatGPT subscription",
            entry_type=dr.DeviceEntryType.SERVICE,
        )
        self._pending: dict[str, Pending] = {}

    @property
    def supported_languages(self) -> list[str] | Literal["*"]:
        """Any language; the router examples are Russian."""
        return "*"

    async def async_added_to_hass(self) -> None:
        """Register as an agent."""
        await super().async_added_to_hass()
        conversation.async_set_agent(self.hass, self.entry, self)

    async def async_will_remove_from_hass(self) -> None:
        """Unregister."""
        conversation.async_unset_agent(self.hass, self.entry)
        await super().async_will_remove_from_hass()

    def _opt(self, key: str, default: Any) -> Any:
        return self.entry.options.get(key, default)

    async def _async_handle_message(
        self,
        user_input: conversation.ConversationInput,
        chat_log: conversation.ChatLog,
    ) -> conversation.ConversationResult:
        """Route the phrase, falling back to the LLM."""
        timings = Timings()
        record: dict[str, Any] = {
            "text": user_input.text,
            "conversation_id": chat_log.conversation_id,
            "device_id": user_input.device_id,
        }
        try:
            if self._opt(CONF_ROUTER, DEFAULT_ROUTER):
                result = await self._async_route(user_input, chat_log, record)
                timings.mark("router")
                if result is not None:
                    return result
            return await self._async_llm(user_input, chat_log, timings, record)
        finally:
            timings.mark("done")
            record.update(timings.as_dict())
            self.entry.runtime_data.journal.record(record)

    # ---- Router ------------------------------------------------------------

    def _areas(self) -> dict[str, list[str]]:
        return {
            area.id: [area.name, *sorted(area.aliases)]
            for area in ar.async_get(self.hass).async_list_areas()
        }

    def _device_area(self, user_input: conversation.ConversationInput) -> str | None:
        dev_reg = dr.async_get(self.hass)
        device_id = user_input.device_id
        if device_id is None and user_input.satellite_id:
            entry = er.async_get(self.hass).async_get(user_input.satellite_id)
            device_id = entry.device_id if entry else None
        if device_id and (device := dev_reg.async_get(device_id)):
            return device.area_id
        return None

    def _area_entities(self, area_id: str, domains: tuple[str, ...]) -> list[str]:
        ent_reg = er.async_get(self.hass)
        ids = {e.entity_id for e in er.async_entries_for_area(ent_reg, area_id)}
        for device in dr.async_entries_for_area(dr.async_get(self.hass), area_id):
            ids.update(
                e.entity_id
                for e in er.async_entries_for_device(ent_reg, device.id)
                if e.area_id is None
            )
        return sorted(
            entity_id
            for entity_id in ids
            if entity_id.split(".", 1)[0] in domains
            and async_should_expose(self.hass, ASSISTANT, entity_id)
            and (state := self.hass.states.get(entity_id)) is not None
            and state.state not in (STATE_UNAVAILABLE, STATE_UNKNOWN)
        )

    async def _async_route(
        self,
        user_input: conversation.ConversationInput,
        chat_log: conversation.ChatLog,
        record: dict[str, Any],
    ) -> conversation.ConversationResult | None:
        """Handle the phrase locally, or return None to use the LLM."""
        conv_id = chat_log.conversation_id
        text = user_input.text
        hit = find_area(text, self._areas())
        router = self.entry.runtime_data.router

        pending = self._pending.pop(conv_id, None)
        if pending and pending.expires > time.monotonic() and hit and len(words(text)) <= 4:
            record.update(route="router", command=pending.command.id, answer_to="area")
            return await self._async_run(user_input, chat_log, pending.command, hit, record)

        if is_compound(text):
            record["route_reason"] = "compound"
            return None
        match = router.match(hit.rest if hit else text)
        if match is None:
            return None
        record.update(candidate=match.command.id, score=round(match.score, 3))
        record["margin"] = round(match.margin, 3)
        threshold = match.command.threshold or self._opt(
            CONF_ROUTER_THRESHOLD, DEFAULT_ROUTER_THRESHOLD
        )
        if match.score < threshold or match.margin < self._opt(
            CONF_ROUTER_MARGIN, DEFAULT_ROUTER_MARGIN
        ):
            record["route_reason"] = "low_confidence"
            return None
        record.update(route="router", command=match.command.id)
        return await self._async_run(user_input, chat_log, match.command, hit, record)

    async def _async_run(
        self,
        user_input: conversation.ConversationInput,
        chat_log: conversation.ChatLog,
        command: Command,
        hit: AreaHit | None,
        record: dict[str, Any],
    ) -> conversation.ConversationResult | None:
        area_id = hit.area_id if hit else self._device_area(user_input)
        if command.needs_area and area_id is None:
            self._pending[chat_log.conversation_id] = Pending(
                command, time.monotonic() + PENDING_TTL
            )
            record["asked"] = "area"
            return self._reply(user_input, chat_log, ASK_AREA)

        targets = self._area_entities(area_id, command.domains) if area_id else []
        if command.needs_area and not targets:
            record.update(route="llm", route_reason="no_targets", area=area_id)
            return None
        if command.defer_if_all and all(
            (s := self.hass.states.get(t)) is not None and s.state == command.defer_if_all
            for t in targets
        ):
            # "Темновато" with the light already on probably means "brighter": let the LLM decide.
            record.update(route="llm", route_reason="already_" + command.defer_if_all)
            return None

        domain, service = command.service.split(".", 1)
        data = dict(command.data)
        if targets:
            data["entity_id"] = targets
        await self.hass.services.async_call(
            domain, service, data, blocking=True, context=user_input.context
        )
        record.update(area=area_id, targets=targets)
        where = f" {hit.phrase}" if hit else ""
        return self._reply(user_input, chat_log, command.reply.format(where=where))

    def _reply(
        self,
        user_input: conversation.ConversationInput,
        chat_log: conversation.ChatLog,
        speech: str,
    ) -> conversation.ConversationResult:
        chat_log.async_add_assistant_content_without_tools(
            conversation.AssistantContent(agent_id=self.entity_id, content=speech)
        )
        response = intent.IntentResponse(language=user_input.language)
        response.async_set_speech(speech)
        return conversation.ConversationResult(
            response=response,
            conversation_id=chat_log.conversation_id,
            continue_conversation=chat_log.continue_conversation,
        )

    # ---- LLM ---------------------------------------------------------------

    def _live_state(self) -> str:
        lines = []
        for entity_id, info in async_get_exposed_entities(self.hass, ASSISTANT).items():
            attrs = info.get("attributes", {})
            extra = "".join(
                f", {k}={attrs[k]}" for k in ("brightness_pct", "current_temperature") if k in attrs
            )
            where = f" [{info['areas']}]" if info.get("areas") else ""
            lines.append(f"- {entity_id} ({info['names']}){where}: {info.get('state')}{extra}")
        return "Текущие состояния:\n" + "\n".join(lines) if lines else ""

    async def _async_llm(
        self,
        user_input: conversation.ConversationInput,
        chat_log: conversation.ChatLog,
        timings: Timings,
        record: dict[str, Any],
    ) -> conversation.ConversationResult:
        record.setdefault("route", "llm")
        extra = user_input.extra_system_prompt
        if area_id := self._device_area(user_input):
            area = ar.async_get(self.hass).async_get_area(area_id)
            here = f"Пользователь говорит из комнаты «{area.name}»." if area else None
            extra = "\n".join(p for p in (extra, here) if p)
        try:
            await chat_log.async_provide_llm_data(
                user_input.as_llm_context(DOMAIN),
                llm.LLM_API_ASSIST,
                self._opt(CONF_PROMPT, DEFAULT_PROMPT),
                extra,
            )
        except conversation.ConverseError as err:
            return err.as_conversation_result()

        instructions = chat_log.content[0].content
        if self._opt(CONF_LIVE_STATE, DEFAULT_LIVE_STATE):
            # Saves a GetLiveContext round trip for "is it on?" style decisions.
            instructions = f"{instructions}\n{self._live_state()}"
        api = chat_log.llm_api
        tools = [format_tool(t, api.custom_serializer) for t in api.tools] if api else []
        model = self._opt(CONF_MODEL, DEFAULT_MODEL)
        record["model"] = model
        tool_calls: list[dict[str, Any]] = []

        for _ in range(MAX_TOOL_ITERATIONS):
            timings.llm_calls += 1
            history = trim_history(
                chat_log.content[1:], int(self._opt(CONF_MAX_HISTORY, DEFAULT_MAX_HISTORY))
            )
            events = self.entry.runtime_data.client.stream(
                model=model,
                instructions=instructions,
                input=to_input(history),
                tools=tools,
                tool_choice="auto",
                parallel_tool_calls=True,
                reasoning={"effort": self._opt(CONF_REASONING_EFFORT, DEFAULT_REASONING_EFFORT)},
                prompt_cache_key=self.entry.entry_id,
            )
            added = [
                content
                async for content in chat_log.async_add_delta_content_stream(
                    self.entity_id, transform_stream(events, timings)
                )
            ]
            timings.mark(f"llm_{timings.llm_calls}")
            for content in added:
                if isinstance(content, conversation.AssistantContent):
                    tool_calls.extend(
                        {"tool": c.tool_name, "args": c.tool_args} for c in content.tool_calls or []
                    )
            if not chat_log.unresponded_tool_results:
                break
            if self._opt(CONF_SINGLE_PASS, DEFAULT_SINGLE_PASS) and (
                speech := self._single_pass_speech(added)
            ):
                # The model already said what it is doing: skip the second round trip.
                chat_log.async_add_assistant_content_without_tools(
                    conversation.AssistantContent(agent_id=self.entity_id, content=speech)
                )
                record["single_pass"] = True
                break
        else:
            raise HomeAssistantError("Too many tool rounds")

        record["tool_calls"] = tool_calls
        return conversation.async_get_result_from_chat_log(user_input, chat_log)

    @staticmethod
    def _single_pass_speech(added: list[conversation.Content]) -> str | None:
        """The text sent with tool calls, if every tool succeeded."""
        speech = None
        for content in added:
            if isinstance(content, conversation.AssistantContent) and content.content:
                speech = content.content.strip()
            if isinstance(content, conversation.ToolResultContent):
                data = content.tool_result
                if (
                    not isinstance(data, dict)
                    or data.get("error")
                    or (data.get("response_type") == "error")
                ):
                    return None
                if content.tool_name.endswith("GetLiveContext"):
                    return None
        return speech or None
