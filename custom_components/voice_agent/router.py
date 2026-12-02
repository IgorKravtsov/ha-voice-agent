"""Fast first-pass router: decides in microseconds whether a phrase is a known command.

Pure Python, no Home Assistant imports, so it is cheap on a Raspberry Pi and easy to test.
Similarity is cosine over character 3-grams of words, which copes with Russian word forms
("темно", "темновато", "темнота") without a stemmer.
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field
import math
import re
from typing import Any

import voluptuous as vol

PREPOSITIONS = frozenset({"в", "во", "на", "у", "из", "по"})
CHAIN_MARKERS = ("потом", "затем", "а также", "после этого", "и ещё", "и еще")
NEGATION = re.compile(r"(^|\s)(не|нет|никогда)(\s|$)")
WORD = re.compile(r"[0-9a-zа-я]+")


@dataclass(frozen=True)
class Command:
    """A command the router may run without the LLM."""

    id: str
    examples: tuple[str, ...]
    service: str
    domains: tuple[str, ...]
    reply: str
    data: Mapping[str, Any] = field(default_factory=dict)
    needs_area: bool = True
    threshold: float | None = None
    defer_if_all: str | None = None
    """Hand over to the LLM when every target is already in this state."""


@dataclass(frozen=True)
class Match:
    """Best command for a phrase."""

    command: Command
    score: float
    margin: float


@dataclass(frozen=True)
class AreaHit:
    """An area named in the phrase."""

    area_id: str
    phrase: str
    """The words as spoken, with the preposition, e.g. "в зале"."""
    rest: str
    """The phrase with those words removed."""


DEFAULT_COMMANDS: tuple[Command, ...] = (
    Command(
        id="light_on",
        examples=(
            "включи свет",
            "зажги свет",
            "темно",
            "темновато",
            "что-то темновато",
            "ничего не видно",
            "мрачно тут",
            "сделай светло",
            "дай свет",
            "свет",
        ),
        service="light.turn_on",
        domains=("light",),
        reply="Включаю свет{where}.",
        defer_if_all="on",
    ),
    Command(
        id="light_off",
        examples=(
            "выключи свет",
            "погаси свет",
            "выруби свет",
            "свет не нужен",
            "слишком светло",
            "убери свет",
        ),
        service="light.turn_off",
        domains=("light",),
        reply="Выключаю свет{where}.",
        defer_if_all="off",
    ),
)

COMMAND_SCHEMA = vol.Schema(
    {
        vol.Required("examples"): vol.All([vol.All(str, vol.Length(min=1))], vol.Length(min=1)),
        vol.Required("service"): vol.Match(r"^[a-z_]+\.[a-z_]+$"),
        vol.Required("domains"): vol.All([str], vol.Length(min=1)),
        vol.Required("reply"): str,
        vol.Optional("data", default=dict): dict,
        vol.Optional("needs_area", default=True): bool,
        vol.Optional("threshold"): vol.All(vol.Coerce(float), vol.Range(min=0, max=1)),
        vol.Optional("defer_if_all"): str,
    }
)
FILE_SCHEMA = vol.Schema(
    {
        vol.Optional("replace_defaults", default=False): bool,
        vol.Optional("commands", default=dict): {str: COMMAND_SCHEMA},
    }
)


def load_commands(raw: Any) -> tuple[Command, ...]:
    """Commands from the YAML file content, merged over the defaults by id."""
    if raw is None:
        return DEFAULT_COMMANDS
    conf = FILE_SCHEMA(raw)
    commands = {} if conf["replace_defaults"] else {c.id: c for c in DEFAULT_COMMANDS}
    for cid, c in conf["commands"].items():
        commands[cid] = Command(
            id=cid,
            examples=tuple(c["examples"]),
            service=c["service"],
            domains=tuple(c["domains"]),
            reply=c["reply"],
            data=c["data"],
            needs_area=c["needs_area"],
            threshold=c.get("threshold"),
            defer_if_all=c.get("defer_if_all"),
        )
    return tuple(commands.values())


def normalize(text: str) -> str:
    """Lowercase, ё→е, keep letters and digits."""
    return " ".join(WORD.findall(text.lower().replace("ё", "е")))


def words(text: str) -> list[str]:
    """Normalized words."""
    return normalize(text).split()


def _vector(text: str) -> Counter[str]:
    grams: Counter[str] = Counter()
    for w in words(text):
        padded = f" {w} "
        grams.update(padded[i : i + 3] for i in range(len(padded) - 2))
    return grams


def _cosine(a: Counter[str], b: Counter[str]) -> float:
    if not a or not b:
        return 0.0
    dot = sum(v * b[k] for k, v in a.items() if k in b)
    return dot / (
        math.sqrt(sum(v * v for v in a.values())) * math.sqrt(sum(v * v for v in b.values()))
    )


def same_word(a: str, b: str) -> bool:
    """True when two Russian word forms likely share a stem ("зал"/"зале", "кухня"/"кухне")."""
    if a == b:
        return True
    if min(len(a), len(b)) < 3:
        return False
    common = 0
    for x, y in zip(a, b, strict=False):
        if x != y:
            break
        common += 1
    return common >= max(3, min(len(a), len(b)) - 2)


def find_area(text: str, areas: Mapping[str, Iterable[str]]) -> AreaHit | None:
    """Find an area name or alias in the phrase. Longest name wins."""
    tokens = words(text)
    best: tuple[int, int, int, str] | None = None  # (length, start, end, area_id)
    for area_id, names in areas.items():
        for name in names:
            target = words(name)
            if not target:
                continue
            for start in range(len(tokens) - len(target) + 1):
                if all(same_word(t, n) for t, n in zip(tokens[start:], target, strict=False)):
                    end = start + len(target)
                    if best is None or len(target) > best[0]:
                        best = (len(target), start, end, area_id)
    if best is None:
        return None
    _, start, end, area_id = best
    if start > 0 and tokens[start - 1] in PREPOSITIONS:
        start -= 1
    return AreaHit(
        area_id=area_id,
        phrase=" ".join(tokens[start:end]),
        rest=" ".join(tokens[:start] + tokens[end:]),
    )


def is_compound(text: str) -> bool:
    """Chains and negations go to the LLM: the router knows single, positive commands."""
    norm = normalize(text)
    padded = f" {norm} "
    if NEGATION.search(norm) and not _is_example_negation(norm):
        return True
    if " и " in padded or "," in text:
        return True
    return any(f" {marker} " in padded for marker in CHAIN_MARKERS)


_NEGATED_EXAMPLES = ("ничего не видно", "свет не нужен")


def _is_example_negation(norm: str) -> bool:
    return any(example in norm for example in _NEGATED_EXAMPLES)


class Router:
    """Matches a phrase to the closest command example."""

    def __init__(self, commands: Iterable[Command]) -> None:
        """Precompute example vectors."""
        self.commands = tuple(commands)
        self._examples = [
            (command, _vector(example), words(example))
            for command in self.commands
            for example in command.examples
        ]

    def match(self, text: str) -> Match | None:
        """Best command with its score and the gap to the runner-up command."""
        vec = _vector(text)
        tokens = words(text)
        best: dict[str, tuple[Command, float]] = {}
        for command, example, ex_words in self._examples:
            score = _cosine(vec, example)
            # Every example word must be present: "выключи" alone is not "выключи свет".
            covered = sum(any(same_word(t, w) for t in tokens) for w in ex_words)
            score *= covered / len(ex_words) if ex_words else 0.0
            # Extra words beyond the example make the phrase less likely to be just this command.
            score *= 1.0 / (1.0 + 0.15 * max(0, len(tokens) - len(ex_words) - 1))
            if score > best.get(command.id, (command, -1.0))[1]:
                best[command.id] = (command, score)
        if not best:
            return None
        ranked = sorted(best.values(), key=lambda item: item[1], reverse=True)
        top, score = ranked[0]
        runner_up = ranked[1][1] if len(ranked) > 1 else 0.0
        return Match(command=top, score=score, margin=score - runner_up)
