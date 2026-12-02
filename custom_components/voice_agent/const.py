"""Constants for Voice Agent."""

from __future__ import annotations

import logging
from typing import Final

DOMAIN: Final = "voice_agent"
LOGGER = logging.getLogger(__package__)

# ChatGPT subscription (the same OAuth client and endpoint Codex CLI uses).
AUTH_ISSUER: Final = "https://auth.openai.com"
OAUTH_CLIENT_ID: Final = "app_EMoamEEZ73f0CkXaXp7hrann"
CODEX_BASE_URL: Final = "https://chatgpt.com/backend-api/codex"
ORIGINATOR: Final = "ha-voice-agent"
JWT_AUTH_CLAIM: Final = "https://api.openai.com/auth"
JWT_PROFILE_CLAIM: Final = "https://api.openai.com/profile"
LOGIN_TIMEOUT: Final = 15 * 60
REFRESH_MARGIN: Final = 300

CONF_ACCESS_TOKEN: Final = "access_token"
CONF_REFRESH_TOKEN: Final = "refresh_token"

# Options.
CONF_MODEL: Final = "model"
CONF_REASONING_EFFORT: Final = "reasoning_effort"
CONF_ROUTER: Final = "router"
CONF_ROUTER_THRESHOLD: Final = "router_threshold"
CONF_ROUTER_MARGIN: Final = "router_margin"
CONF_SINGLE_PASS: Final = "single_pass"
CONF_LIVE_STATE: Final = "live_state"
CONF_MAX_HISTORY: Final = "max_history"

DEFAULT_MODEL: Final = "gpt-6-luna"
DEFAULT_REASONING_EFFORT: Final = "low"
REASONING_EFFORTS: Final = ["low", "medium", "high"]
DEFAULT_ROUTER: Final = True
DEFAULT_ROUTER_THRESHOLD: Final = 0.6
DEFAULT_ROUTER_MARGIN: Final = 0.08
DEFAULT_SINGLE_PASS: Final = True
DEFAULT_LIVE_STATE: Final = True
DEFAULT_MAX_HISTORY: Final = 10

DEFAULT_PROMPT: Final = (
    "Ты голосовой помощник умного дома. Отвечай по-русски, коротко, одной фразой: "
    "ответ будет озвучен. Понимай намерение, а не только слова: «темновато» значит "
    "включить свет. Если не ясно, о какой комнате или устройстве речь, и комнату "
    "нельзя понять из контекста, задай один короткий вопрос. Если нужно действие, "
    "в том же ответе вызови инструменты и скажи, что делаешь, например «Включаю свет в зале.»"
)

MAX_TOOL_ITERATIONS: Final = 5
PENDING_TTL: Final = 60
COMMANDS_FILE: Final = "voice_agent_commands.yaml"
DATA_DIR: Final = "voice_agent"
DECISIONS_FILE: Final = "decisions.jsonl"
DECISIONS_MAX_BYTES: Final = 5 * 1024 * 1024
