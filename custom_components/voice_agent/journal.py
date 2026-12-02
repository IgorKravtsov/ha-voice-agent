"""Decision journal: one JSON line per request, for tuning the router and latency."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from homeassistant.core import HomeAssistant
from homeassistant.util import dt as dt_util

from .const import DATA_DIR, DECISIONS_FILE, DECISIONS_MAX_BYTES, LOGGER


def _append(path: Path, line: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists() and path.stat().st_size > DECISIONS_MAX_BYTES:
        path.replace(path.with_suffix(".1.jsonl"))
    with path.open("a", encoding="utf-8") as f:
        f.write(line + "\n")


class Journal:
    """Appends decisions to <config>/voice_agent/decisions.jsonl."""

    def __init__(self, hass: HomeAssistant) -> None:
        """Initialize."""
        self._hass = hass
        self.path = Path(hass.config.path(DATA_DIR, DECISIONS_FILE))

    def record(self, entry: dict[str, Any]) -> None:
        """Write in the background; never fails the request."""
        line = json.dumps(
            {"ts": dt_util.utcnow().isoformat(), **entry}, ensure_ascii=False, default=str
        )
        LOGGER.info("decision %s", line)
        self._hass.async_create_background_task(self._write(line), "voice_agent journal")

    async def _write(self, line: str) -> None:
        try:
            await self._hass.async_add_executor_job(_append, self.path, line)
        except OSError as err:
            LOGGER.warning("Cannot write %s: %s", self.path, err)
