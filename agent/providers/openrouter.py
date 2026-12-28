from __future__ import annotations

import base64
import json
import mimetypes
import os
from typing import Any

from agent.providers.base import Message, ModelResponse, ToolCall, Usage
from agent.providers.openai import (OpenAIProvider, _cache_written, _cached,
                                    _to_openai_tools)

OPENROUTER_BASE_URL = "https://openrouter.ai/api/v1"
DEFAULT_REASONING = "low"


def _messages(messages: list[Message]) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    for m in messages:
        if m.role == "assistant" and m.tool_calls:
            out.append({
                "role": "assistant", "content": m.content or None,
                "tool_calls": [{"id": tc.id, "type": "function",
                                "function": {"name": tc.name,
                                             "arguments": json.dumps(tc.arguments)}}
                               for tc in m.tool_calls]})
        elif m.role == "tool":
            out.append({"role": "tool", "tool_call_id": m.tool_call_id,
                        "content": m.content})
        elif getattr(m, "images", None):
            parts: list[dict[str, Any]] = [{"type": "text", "text": m.content or ""}]
            for path in m.images:
                mime = mimetypes.guess_type(path)[0] or "image/png"
                with open(path, "rb") as fh:
                    b64 = base64.b64encode(fh.read()).decode()
                parts.append({"type": "image_url",
                              "image_url": {"url": f"data:{mime};base64,{b64}"}})
            out.append({"role": m.role, "content": parts})
        else:
            out.append({"role": m.role, "content": m.content})
    return out


def _reported_cost(usage: Any) -> float | None:
    """OpenRouter's own figure for the request, when the response has one."""
    v = getattr(usage, "cost", None)
    if v is None:
        v = (getattr(usage, "model_extra", None) or {}).get("cost")
    try:
        return float(v) if v is not None else None
    except (TypeError, ValueError):
        return None


class OpenRouterProvider(OpenAIProvider):
    def __init__(self, model: str, api_key: str):
        super().__init__(model, api_key, base_url=OPENROUTER_BASE_URL)

    def generate(self, messages: list[Message],
                 tools: list[dict[str, Any]] | None = None) -> ModelResponse:
        kwargs: dict[str, Any] = {"model": self.model, "messages": _messages(messages)}
        # Anthropic models cache only what the request marks: the end of the
        # instructions and the newest message. Others cache by themselves.
        plain_messages = [dict(m) for m in kwargs["messages"]]
        if self.model.startswith("anthropic/") and os.environ.get("OPENROUTER_CACHE", "1") != "0":
            for m in kwargs["messages"]:
                if m["role"] == "system" and isinstance(m["content"], str):
                    m["content"] = [{"type": "text", "text": m["content"],
                                     "cache_control": {"type": "ephemeral"}}]
                    break
            last = kwargs["messages"][-1] if kwargs["messages"] else None
            if last is not None and last["role"] != "system":
                c = last.get("content")
                if isinstance(c, str) and c:
                    last["content"] = [{"type": "text", "text": c,
                                        "cache_control": {"type": "ephemeral"}}]
                elif isinstance(c, list) and c:
                    c[-1] = {**c[-1], "cache_control": {"type": "ephemeral"}}
        if tools:
            kwargs["tools"] = _to_openai_tools(tools)
        _r = (os.environ.get("OPENROUTER_REASONING") or DEFAULT_REASONING).strip().lower()
        if _r == "off":
            kwargs["extra_body"] = {"reasoning": {"enabled": False}}
        elif _r in ("low", "medium", "high"):
            kwargs["extra_body"] = {"reasoning": {"effort": _r}}
        # If caching or cost reporting is refused, send the plain request once.
        plain = {**kwargs, "messages": plain_messages}
        if "extra_body" in kwargs:
            plain["extra_body"] = dict(kwargs["extra_body"])
        kwargs.setdefault("extra_body", {})["usage"] = {"include": True}
        try:
            response = self.client.chat.completions.create(**kwargs)
        except Exception as e:
            if getattr(e, "status_code", None) not in (400, 422):
                raise
            print(f"  note: request refused with caching/cost reporting "
                  f"({str(e)[:120]}); sent again without them")
            if "easoning" in str(e) and "reasoning" in (plain.get("extra_body") or {}):
                plain["extra_body"] = {k: v for k, v in plain["extra_body"].items()
                                       if k != "reasoning"}
            response = self.client.chat.completions.create(**plain)
        choice = response.choices[0].message
        calls = []
        for tc in (choice.tool_calls or []):
            try:
                args = json.loads(tc.function.arguments or "{}")
            except json.JSONDecodeError as e:
                args = {"_malformed_arguments": str(e)}
            calls.append(ToolCall(id=tc.id, name=tc.function.name, arguments=args))
        usage = Usage(
            input_tokens=response.usage.prompt_tokens if response.usage else 0,
            output_tokens=response.usage.completion_tokens if response.usage else 0,
            cached_input_tokens=_cached(response.usage),
            cache_write_tokens=_cache_written(response.usage),
            cost=_reported_cost(response.usage))
        return ModelResponse(text=choice.content or "", tool_calls=calls,
                             usage=usage, raw=response)
