"""Conversation agent tests: router path, follow-up question, LLM path."""

from __future__ import annotations

from collections.abc import AsyncIterator
import json
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from unittest.mock import patch

from homeassistant.components import conversation
from homeassistant.components.homeassistant.exposed_entities import async_expose_entity
from homeassistant.core import Context, HomeAssistant
from homeassistant.helpers import area_registry as ar, entity_registry as er, intent
from homeassistant.setup import async_setup_component
import pytest
from pytest_homeassistant_custom_component.common import MockConfigEntry, async_mock_service

from custom_components.voice_agent.client import CodexClient

from .conftest import setup_entry

LIGHT = "light.zal_lustra"


@pytest.fixture
async def home(hass: HomeAssistant, config_entry: MockConfigEntry) -> dict[str, Any]:
    """An area «Зал» with one exposed light that is off, and the agent set up."""
    assert await async_setup_component(hass, "conversation", {})
    assert await async_setup_component(hass, "intent", {})
    zal = ar.async_get(hass).async_create("Зал")
    ar.async_get(hass).async_create("Кухня")
    er.async_get(hass).async_get_or_create(
        "light", "test", "lustra", suggested_object_id="zal_lustra"
    )
    er.async_get(hass).async_update_entity(LIGHT, area_id=zal.id, name="Люстра")
    hass.states.async_set(LIGHT, "off", {"friendly_name": "Люстра"})
    async_expose_entity(hass, conversation.DOMAIN, LIGHT, True)
    await setup_entry(hass, config_entry)
    agent_id = er.async_get(hass).async_get_entity_id(
        "conversation", "voice_agent", config_entry.entry_id
    )
    assert agent_id
    return {"agent_id": agent_id, "on": async_mock_service(hass, "light", "turn_on")}


async def converse(
    hass: HomeAssistant, text: str, agent_id: str, conversation_id: str | None = None
) -> conversation.ConversationResult:
    return await conversation.async_converse(
        hass, text, conversation_id, Context(), language="ru", agent_id=agent_id
    )


def ev(kind: str, **kwargs: Any) -> SimpleNamespace:
    return SimpleNamespace(type=kind, **kwargs)


def completed() -> SimpleNamespace:
    usage = SimpleNamespace(
        input_tokens=900, output_tokens=20, input_tokens_details=SimpleNamespace(cached_tokens=800)
    )
    return ev("response.completed", response=SimpleNamespace(usage=usage))


class FakeStream:
    """Replaces CodexClient.stream; one scripted list of events per call."""

    def __init__(self, *rounds: list[SimpleNamespace]) -> None:
        self.rounds = list(rounds)
        self.calls: list[dict[str, Any]] = []

    def __call__(self, **kwargs: Any) -> AsyncIterator[Any]:
        self.calls.append(kwargs)
        events = self.rounds.pop(0)

        async def gen() -> AsyncIterator[Any]:
            for event in events:
                yield event

        return gen()


def tool_call(name: str, args: dict[str, Any], call_id: str = "call_1") -> SimpleNamespace:
    item = SimpleNamespace(
        type="function_call", call_id=call_id, name=name, arguments=json.dumps(args)
    )
    return ev("response.output_item.done", item=item)


async def test_router_turns_on_light_without_llm(hass: HomeAssistant, home: dict[str, Any]) -> None:
    fake = FakeStream()
    with patch.object(CodexClient, "stream", fake):
        result = await converse(hass, "Темновато в зале", home["agent_id"])
    assert result.response.speech["plain"]["speech"] == "Включаю свет в зале."
    assert len(home["on"]) == 1
    assert home["on"][0].data["entity_id"] == [LIGHT]
    assert fake.calls == []


async def test_router_asks_for_room_then_acts(hass: HomeAssistant, home: dict[str, Any]) -> None:
    with patch.object(CodexClient, "stream", FakeStream()):
        first = await converse(hass, "что-то темновато", home["agent_id"])
        assert first.response.speech["plain"]["speech"] == "В какой комнате?"
        assert first.continue_conversation is True
        assert home["on"] == []
        second = await converse(hass, "в зале", home["agent_id"], first.conversation_id)
    assert second.response.speech["plain"]["speech"] == "Включаю свет в зале."
    assert home["on"][0].data["entity_id"] == [LIGHT]


async def test_light_already_on_goes_to_llm(hass: HomeAssistant, home: dict[str, Any]) -> None:
    hass.states.async_set(LIGHT, "on", {"friendly_name": "Люстра", "brightness": 80})
    fake = FakeStream(
        [
            ev("response.output_text.delta", delta="Свет уже горит, сделать ярче?"),
            completed(),
        ]
    )
    with patch.object(CodexClient, "stream", fake):
        result = await converse(hass, "темновато в зале", home["agent_id"])
    assert result.response.speech["plain"]["speech"] == "Свет уже горит, сделать ярче?"
    assert result.continue_conversation is True
    assert len(fake.calls) == 1
    # Live state saves a GetLiveContext round trip.
    assert f"{LIGHT} (Люстра) [Зал]: on, brightness_pct=31" in fake.calls[0]["instructions"]


async def test_llm_single_pass(hass: HomeAssistant, home: dict[str, Any]) -> None:
    fake = FakeStream(
        [
            ev("response.output_text.delta", delta="Включаю свет "),
            ev("response.output_text.delta", delta="в зале."),
            tool_call("intent__HassTurnOn", {"area": "Зал", "domain": ["light"]}),
            completed(),
        ]
    )
    with patch.object(CodexClient, "stream", fake):
        result = await converse(hass, "сделай так, чтобы в зале было уютно", home["agent_id"])
    assert result.response.speech["plain"]["speech"] == "Включаю свет в зале."
    assert len(fake.calls) == 1, "the second round trip must be skipped"
    assert home["on"][0].data["entity_id"] == [LIGHT]
    call = fake.calls[0]
    assert call["model"] == "gpt-6-luna"
    assert call["reasoning"] == {"effort": "low"}
    assert call["input"] == [
        {"type": "message", "role": "user", "content": "сделай так, чтобы в зале было уютно"}
    ]
    assert any(t["name"] == "intent__HassTurnOn" for t in call["tools"])


async def test_llm_second_round_when_model_said_nothing(
    hass: HomeAssistant, home: dict[str, Any]
) -> None:
    fake = FakeStream(
        [tool_call("intent__HassTurnOn", {"area": "Зал", "domain": ["light"]}), completed()],
        [ev("response.output_text.delta", delta="Готово."), completed()],
    )
    with patch.object(CodexClient, "stream", fake):
        result = await converse(hass, "сделай уютно в зале", home["agent_id"])
    assert result.response.speech["plain"]["speech"] == "Готово."
    assert len(fake.calls) == 2
    second_input = fake.calls[1]["input"]
    assert second_input[1]["type"] == "function_call"
    assert second_input[2]["type"] == "function_call_output"


async def test_single_pass_off(
    hass: HomeAssistant, home: dict[str, Any], config_entry: MockConfigEntry
) -> None:
    hass.config_entries.async_update_entry(config_entry, options={"single_pass": False})
    await hass.async_block_till_done()
    fake = FakeStream(
        [
            ev("response.output_text.delta", delta="Включаю."),
            tool_call("intent__HassTurnOn", {"area": "Зал", "domain": ["light"]}),
            completed(),
        ],
        [ev("response.output_text.delta", delta="Включил свет в зале."), completed()],
    )
    with patch.object(CodexClient, "stream", fake):
        result = await converse(hass, "сделай уютно в зале", home["agent_id"])
    assert result.response.speech["plain"]["speech"] == "Включил свет в зале."
    assert len(fake.calls) == 2


async def test_history_is_kept_between_turns(hass: HomeAssistant, home: dict[str, Any]) -> None:
    fake = FakeStream(
        [ev("response.output_text.delta", delta="В какой комнате сделать уютно?"), completed()],
        [
            ev("response.output_text.delta", delta="Включаю свет в зале."),
            tool_call("intent__HassTurnOn", {"area": "Зал", "domain": ["light"]}),
            completed(),
        ],
    )
    with patch.object(CodexClient, "stream", fake):
        first = await converse(hass, "сделай уютно", home["agent_id"])
        assert first.continue_conversation is True
        await converse(hass, "там где диван", home["agent_id"], first.conversation_id)
    assert [i.get("content") for i in fake.calls[1]["input"]] == [
        "сделай уютно",
        "В какой комнате сделать уютно?",
        "там где диван",
    ]


async def test_llm_error_is_reported(hass: HomeAssistant, home: dict[str, Any]) -> None:
    fake = FakeStream([ev("response.failed", response=SimpleNamespace(error="quota"))])
    with patch.object(CodexClient, "stream", fake):
        result = await converse(hass, "расскажи анекдот", home["agent_id"])
    assert result.response.response_type is intent.IntentResponseType.ERROR


async def test_journal_records_decisions(hass: HomeAssistant, home: dict[str, Any]) -> None:
    with patch.object(CodexClient, "stream", FakeStream()):
        await converse(hass, "темновато в зале", home["agent_id"])
    await hass.async_block_till_done()
    path = Path(hass.config.path("voice_agent", "decisions.jsonl"))
    lines = (await hass.async_add_executor_job(path.read_text)).splitlines()
    record = json.loads(lines[-1])
    assert record["route"] == "router"
    assert record["command"] == "light_on"
    assert record["targets"] == [LIGHT]
    assert "router" in record["ms"]
