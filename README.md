# Voice Agent for Home Assistant

A Home Assistant conversation agent (HACS custom integration) tuned for speed. It uses your **ChatGPT
subscription** through the OpenAI SDK, the same sign-in and endpoint as Codex CLI, so there is no API key and
no per-token bill.

Every phrase goes through three stages, fastest first:

```
speech → text
  → [0] Home Assistant's built-in intents     ("Prefer handling commands locally" in the pipeline)
  → [1] fast router, ~1 ms, no network        (known commands, with confidence and room slot)
        ├─ confident, room known   → act + short reply
        ├─ confident, room missing → "В какой комнате?" and wait for the answer
        └─ not confident / chain / negation → [2]
  → [2] LLM (gpt-6-luna by default) with Home Assistant's Assist tools
```

## Install

1. HACS → Integrations → ⋮ → Custom repositories → `https://github.com/IgorKravtsov/ha-voice-agent`, type
   Integration. Install **Voice Agent** and restart Home Assistant.
2. Settings → Devices & services → Add integration → **Voice Agent**. Open the link it shows, sign in with your
   ChatGPT account and enter the code. The dialog continues by itself.
3. Settings → Voice assistants → your assistant → Conversation agent: **ChatGPT (…)**. Turn on **Prefer handling
   commands locally**.
4. Expose the devices the agent may control (Settings → Voice assistants → Expose), and put them in areas.

Sign in with a separate login, not a copy of `~/.codex/auth.json`: refresh tokens rotate, and two copies log
each other out.

## Options (speed knobs)

| Option | Default | Effect |
|---|---|---|
| Model | `gpt-6-luna` | any model your subscription offers |
| Reasoning effort | `low` | lower is faster |
| Fast router | on | known commands never reach the LLM |
| Router: minimum similarity | 0.6 | higher → fewer local actions |
| Router: minimum gap | 0.08 | gap to the second-best command |
| One LLM request | on | if the model said what it does together with its tool calls, skip the second request |
| Send device states | on | saves a `GetLiveContext` round trip; longer prompt |
| Turns to remember | 10 | conversation history sent to the model |

## Router commands

Defaults: `light_on` («темновато», «включи свет», «ничего не видно» …) and `light_off`. Add your own in
`<config>/voice_agent_commands.yaml`; they are merged over the defaults by id and reloaded when you save the
options:

```yaml
commands:
  vacuum_start:
    examples: ["запусти пылесос", "пропылесось", "убери пыль"]
    service: vacuum.start
    domains: [vacuum]
    needs_area: false
    reply: "Запускаю пылесос."
  light_on:            # override a default
    examples: ["темновато", "включи свет", "зажги свет", "дай света"]
    service: light.turn_on
    domains: [light]
    reply: "Включаю свет{where}."
    defer_if_all: "on"   # all lights already on → let the LLM decide (maybe "brighter")
# replace_defaults: true
```

`{where}` becomes the room as you said it («в зале»), or nothing when the room came from the speaking device's
area. Chains («…и запусти пылесос»), negations («не включай») and low-confidence phrases always go to the LLM.

## Tuning with the decision journal

Each request appends a line to `<config>/voice_agent/decisions.jsonl`: the phrase, route (`router`/`llm`),
candidate command with score and margin, why it went to the LLM, the LLM's tool calls, and timings in ms
(`router`, `first_output`, `llm_1`, `done`) with token usage. Phrases the LLM resolved to a simple action are
candidates for new router examples.

## Caveats

- The ChatGPT endpoint (`chatgpt.com/backend-api/codex`) is not a public API. OpenAI can change it at any time.
- Limits are shared with your other Codex/ChatGPT use.
- When the refresh token dies, Home Assistant shows a re-authentication prompt.

## Development

```
uv venv -p 3.14 .venv && uv pip install -p .venv -r requirements_test.txt
.venv/bin/ruff check . && .venv/bin/ruff format --check . && .venv/bin/pytest
```
