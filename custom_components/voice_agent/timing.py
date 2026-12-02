"""Per-request latency marks."""

from __future__ import annotations

from dataclasses import dataclass, field
import time
from typing import Any


@dataclass
class Timings:
    """Milliseconds since the request started, by stage."""

    start: float = field(default_factory=time.perf_counter)
    marks: dict[str, float] = field(default_factory=dict)
    usage: dict[str, Any] | None = None
    llm_calls: int = 0

    def mark(self, name: str) -> None:
        """Record a stage; repeated names keep the first time."""
        self.marks.setdefault(name, round((time.perf_counter() - self.start) * 1000, 1))

    def as_dict(self) -> dict[str, Any]:
        """For logs and the decision journal."""
        return {"ms": self.marks, "usage": self.usage, "llm_calls": self.llm_calls}
