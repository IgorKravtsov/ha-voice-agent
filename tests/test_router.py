"""Router tests: pure functions, no Home Assistant."""

from __future__ import annotations

import pytest

from custom_components.voice_agent.router import (
    DEFAULT_COMMANDS,
    Router,
    find_area,
    is_compound,
    load_commands,
    same_word,
)

AREAS = {"zal": ["Зал"], "kitchen": ["Кухня"], "bed": ["Спальня"], "kids": ["Детская комната"]}
ROUTER = Router(DEFAULT_COMMANDS)


@pytest.mark.parametrize(
    ("a", "b", "same"),
    [
        ("зал", "зале", True),
        ("кухня", "кухне", True),
        ("гостиная", "гостиной", True),
        ("включи", "выключи", False),
        ("в", "во", False),
    ],
)
def test_same_word(a: str, b: str, same: bool) -> None:
    assert same_word(a, b) is same


def test_find_area_keeps_spoken_form() -> None:
    hit = find_area("Темновато в зале!", AREAS)
    assert hit is not None
    assert (hit.area_id, hit.phrase, hit.rest) == ("zal", "в зале", "темновато")


def test_find_area_prefers_longest_name() -> None:
    hit = find_area("включи свет в детской комнате", AREAS)
    assert hit is not None
    assert (hit.area_id, hit.phrase) == ("kids", "в детской комнате")


def test_find_area_none() -> None:
    assert find_area("включи свет", AREAS) is None


@pytest.mark.parametrize(
    ("text", "command"),
    [
        ("темновато", "light_on"),
        ("Что-то темновато", "light_on"),
        ("ничего не видно", "light_on"),
        ("включи свет", "light_on"),
        ("выключи свет", "light_off"),
        ("погаси свет", "light_off"),
    ],
)
def test_confident_matches(text: str, command: str) -> None:
    match = ROUTER.match(text)
    assert match is not None
    assert match.command.id == command
    assert match.score >= 0.6
    assert match.margin >= 0.2


@pytest.mark.parametrize(
    "text", ["выключи", "включи", "включи музыку", "какая погода", "включи пылесос"]
)
def test_unknown_phrases_stay_below_threshold(text: str) -> None:
    match = ROUTER.match(text)
    assert match is None or match.score < 0.6


@pytest.mark.parametrize(
    ("text", "compound"),
    [
        ("включи свет и запусти пылесос", True),
        ("включи свет, потом музыку", True),
        ("не включай свет", True),
        ("ничего не видно", False),
        ("включи свет", False),
    ],
)
def test_is_compound(text: str, compound: bool) -> None:
    assert is_compound(text) is compound


def test_load_commands_merges_over_defaults() -> None:
    commands = load_commands(
        {
            "commands": {
                "vacuum": {
                    "examples": ["запусти пылесос"],
                    "service": "vacuum.start",
                    "domains": ["vacuum"],
                    "reply": "Запускаю.",
                    "needs_area": False,
                }
            }
        }
    )
    assert [c.id for c in commands] == ["light_on", "light_off", "vacuum"]
    assert Router(commands).match("запусти пылесос").command.id == "vacuum"


def test_load_commands_can_replace_defaults() -> None:
    commands = load_commands(
        {
            "replace_defaults": True,
            "commands": {
                "x": {
                    "examples": ["a"],
                    "service": "light.toggle",
                    "domains": ["light"],
                    "reply": "ok",
                }
            },
        }
    )
    assert [c.id for c in commands] == ["x"]


def test_load_commands_none_is_defaults() -> None:
    assert load_commands(None) == DEFAULT_COMMANDS
