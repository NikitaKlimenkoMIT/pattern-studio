from __future__ import annotations

import json
import os
from typing import Any

from openai import OpenAI

from agent.providers.base import Message, ModelResponse, Provider, ToolCall, Usage


def _to_responses_input(messages: list[Message]) -> list[dict[str, Any]]:
    """Convert our Message list to Responses API input items.

    Reasoning models take function tools here and not on chat completions.
    The shapes differ from chat completions - a tool call is a
    top-level `function_call` item keyed by call_id, not a field hanging off
    an assistant message.
    """
    items: list[dict[str, Any]] = []
    for m in messages:
        if m.role == "system":
            items.append({"role": "developer", "content": m.content or ""})
        elif m.role == "tool":
            items.append({
                "type": "function_call_output",
                "call_id": m.tool_call_id,
                "output": m.content or "",
            })
        elif m.role == "assistant":
            if m.content:
                items.append({"role": "assistant", "content": m.content})
            for tc in m.tool_calls or []:
                items.append({
                    "type": "function_call",
                    "call_id": tc.id,
                    "name": tc.name,
                    "arguments": json.dumps(tc.arguments),
                })
        else:
            if m.images:
                import base64
                import mimetypes
                parts = [{"type": "input_text", "text": m.content or ""}]
                for path in m.images:
                    mime = mimetypes.guess_type(path)[0] or "image/png"
                    with open(path, "rb") as fh:
                        b64 = base64.b64encode(fh.read()).decode()
                    parts.append({"type": "input_image",
                                  "image_url": f"data:{mime};base64,{b64}"})
                items.append({"role": m.role, "content": parts})
            else:
                items.append({"role": m.role, "content": m.content or ""})
    return items


def _to_responses_tools(tools: list[dict[str, Any]]) -> list[dict[str, Any]]:
    return [
        {
            "type": "function",
            "name": t["name"],
            "description": t["description"],
            "parameters": t["parameters"],
        }
        for t in tools
    ]


def _to_openai_tools(tools: list[dict[str, Any]]) -> list[dict[str, Any]]:
    return [
        {
            "type": "function",
            "function": {
                "name": t["name"],
                "description": t["description"],
                "parameters": t["parameters"],
            },
        }
        for t in tools
    ]


def _cached(usage: Any) -> int:
    """Cache-hit input tokens. The Responses API reports them under
    usage.input_tokens_details.cached_tokens, chat completions under
    usage.prompt_tokens_details.cached_tokens; both are absent on models or
    SDK versions that do not report caching, which reads as zero."""
    if usage is None:
        return 0
    for attr in ("input_tokens_details", "prompt_tokens_details"):
        details = getattr(usage, attr, None)
        if details is not None:
            n = getattr(details, "cached_tokens", None)
            if n:
                return int(n)
    return 0


def _cache_written(usage: Any) -> int:
    """Cache-write input tokens, when the API reports them."""
    if usage is None:
        return 0
    details = getattr(usage, "input_tokens_details", None)
    if details is None:
        details = getattr(usage, "prompt_tokens_details", None)
    if details is None:
        return 0
    n = getattr(details, "cache_write_tokens", None)
    return int(n or 0)


class OpenAIProvider(Provider):
    def __init__(self, model: str, api_key: str, base_url: str | None = None):
        super().__init__(model, api_key)
        self.client = OpenAI(api_key=api_key, base_url=base_url)

    def generate(
        self, messages: list[Message], tools: list[dict[str, Any]] | None = None
    ) -> ModelResponse:
        items = _to_responses_input(messages)
        kwargs: dict[str, Any] = {"model": self.model, "input": items}
        if tools:
            kwargs["tools"] = _to_responses_tools(tools)
        kwargs["reasoning"] = {"summary": "auto"}
        kwargs["prompt_cache_key"] = os.environ.get("OPENAI_PROMPT_CACHE_KEY",
                                                    "agent-loop")

        try:
            response = self.client.responses.create(**kwargs)
        except Exception:
            kwargs.pop("reasoning", None)
            kwargs.pop("prompt_cache_key", None)
            response = self.client.responses.create(**kwargs)

        tool_calls = [
            ToolCall(id=item.call_id, name=item.name, arguments=json.loads(item.arguments))
            for item in response.output
            if getattr(item, "type", None) == "function_call"
        ]
        usage = Usage(
            input_tokens=response.usage.input_tokens if response.usage else 0,
            output_tokens=response.usage.output_tokens if response.usage else 0,
            cached_input_tokens=_cached(response.usage),
            cache_write_tokens=_cache_written(response.usage),
        )
        bits = []
        for item in response.output:
            if getattr(item, "type", None) != "reasoning":
                continue
            for part in getattr(item, "summary", None) or []:
                t = getattr(part, "text", None) or ""
                if t:
                    bits.append(t)
        return ModelResponse(
            text=response.output_text or "", tool_calls=tool_calls, usage=usage,
            raw=response, reasoning="\n".join(bits)
        )
