"""Translate between Home Assistant's chat log and the Responses API."""

from __future__ import annotations

from collections.abc import AsyncGenerator, AsyncIterator, Callable, Iterable
import json
from typing import Any

from homeassistant.components import conversation
from homeassistant.exceptions import HomeAssistantError
from homeassistant.helpers import llm
from homeassistant.helpers.json import json_dumps
import probatio

from .timing import Timings

UNSUPPORTED_SCHEMA_KEYS = {"oneOf", "anyOf", "allOf", "enum", "not"}


def format_tool(tool: llm.Tool, custom_serializer: Callable[[Any], Any] | None) -> dict[str, Any]:
    """A Home Assistant LLM tool as a Responses function tool."""
    schema = probatio.to_openapi(
        tool.parameters, custom_serializer=custom_serializer, openapi_version="3.1.0"
    )
    schema = {k: v for k, v in schema.items() if k not in UNSUPPORTED_SCHEMA_KEYS}
    return {
        "type": "function",
        "name": tool.name,
        "description": tool.description or "",
        "parameters": schema,
        "strict": False,
    }


def trim_history(content: list[conversation.Content], max_user_turns: int) -> list:
    """Keep the last max_user_turns user turns, cutting only at user messages."""
    user_idx = [i for i, c in enumerate(content) if isinstance(c, conversation.UserContent)]
    if len(user_idx) <= max_user_turns:
        return content
    return content[user_idx[-max_user_turns] :]


def to_input(content: Iterable[conversation.Content]) -> list[dict[str, Any]]:
    """Chat log content (without the system message) as Responses input items."""
    items: list[dict[str, Any]] = []
    last_text: str | None = None
    after_tools = False
    for c in content:
        if isinstance(c, conversation.SystemContent):
            continue
        if isinstance(c, conversation.UserContent):
            items.append({"type": "message", "role": "user", "content": c.content})
            last_text, after_tools = None, False
        elif isinstance(c, conversation.AssistantContent):
            # Single-pass replies repeat the text that came with the tool calls; send it once.
            if c.content and not (after_tools and not c.tool_calls and c.content == last_text):
                items.append({"type": "message", "role": "assistant", "content": c.content})
            if c.content:
                last_text = c.content
            after_tools = False
            for call in c.tool_calls or []:
                if call.external:
                    continue
                items.append(
                    {
                        "type": "function_call",
                        "call_id": call.id,
                        "name": call.tool_name,
                        "arguments": json_dumps(call.tool_args),
                    }
                )
        elif isinstance(c, conversation.ToolResultContent):
            items.append(
                {
                    "type": "function_call_output",
                    "call_id": c.tool_call_id,
                    "output": json_dumps(c.tool_result),
                }
            )
            after_tools = True
    return items


async def transform_stream(
    events: AsyncIterator[Any], timings: Timings
) -> AsyncGenerator[conversation.AssistantContentDeltaDict]:
    """Responses stream events as chat log deltas."""
    started = False

    def start() -> conversation.AssistantContentDeltaDict | None:
        nonlocal started
        if started:
            return None
        started = True
        timings.mark("first_output")
        return {"role": "assistant"}

    async for event in events:
        kind = getattr(event, "type", "")
        if kind == "response.output_text.delta":
            if first := start():
                yield first
            yield {"content": event.delta}
        elif (
            kind == "response.output_item.done"
            and getattr(event.item, "type", "") == "function_call"
        ):
            if first := start():
                yield first
            item = event.item
            try:
                args = json.loads(item.arguments or "{}")
            except ValueError as err:
                raise HomeAssistantError(f"Bad tool arguments from model: {err}") from err
            yield {
                "tool_calls": [llm.ToolInput(id=item.call_id, tool_name=item.name, tool_args=args)]
            }
        elif kind == "response.completed":
            usage = getattr(event.response, "usage", None)
            if usage is not None:
                timings.usage = {
                    "input": getattr(usage, "input_tokens", None),
                    "cached": getattr(
                        getattr(usage, "input_tokens_details", None), "cached_tokens", None
                    ),
                    "output": getattr(usage, "output_tokens", None),
                }
        elif kind in ("response.failed", "response.incomplete", "error"):
            response = getattr(event, "response", None)
            detail = getattr(response, "error", None) or getattr(event, "message", None) or kind
            raise HomeAssistantError(f"ChatGPT response failed: {detail}")
