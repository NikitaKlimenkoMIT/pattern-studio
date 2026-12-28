from __future__ import annotations

from typing import Any

from anthropic import Anthropic

from agent.providers.base import Message, ModelResponse, Provider, ToolCall, Usage


def _to_anthropic_messages(messages: list[Message]) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    i, n = 0, len(messages)
    while i < n:
        m = messages[i]

        if m.role == "system":
            i += 1
            continue

        if m.role == "tool":
            blocks = []
            while i < n and messages[i].role == "tool":
                t = messages[i]
                blocks.append(
                    {"type": "tool_result", "tool_use_id": t.tool_call_id, "content": t.content}
                )
                i += 1
            out.append({"role": "user", "content": blocks})
            continue

        if m.role == "assistant" and m.tool_calls:
            content: list[dict[str, Any]] = []
            if m.content:
                content.append({"type": "text", "text": m.content})
            for tc in m.tool_calls:
                content.append(
                    {"type": "tool_use", "id": tc.id, "name": tc.name, "input": tc.arguments}
                )
            out.append({"role": "assistant", "content": content})
            i += 1
            continue

        out.append({"role": m.role, "content": m.content})
        i += 1

    return out


def _to_anthropic_tools(tools: list[dict[str, Any]]) -> list[dict[str, Any]]:
    return [
        {"name": t["name"], "description": t["description"], "input_schema": t["parameters"]}
        for t in tools
    ]


class AnthropicProvider(Provider):
    STREAMING_THRESHOLD = 20000

    def __init__(self, model: str, api_key: str, effort: str = "medium", max_tokens: int = 16000):
        super().__init__(model, api_key)
        self.client = Anthropic(api_key=api_key)
        self.effort = effort
        self.max_tokens = max_tokens

    def generate(
        self, messages: list[Message], tools: list[dict[str, Any]] | None = None
    ) -> ModelResponse:
        system = "\n".join(m.content for m in messages if m.role == "system")
        payload = _to_anthropic_messages(messages)

        kwargs: dict[str, Any] = {"model": self.model, "messages": payload, "max_tokens": self.max_tokens}
        if system:
            kwargs["system"] = system
        if tools:
            kwargs["tools"] = _to_anthropic_tools(tools)
        if self.effort:
            kwargs["thinking"] = {"type": "adaptive"}
            kwargs["output_config"] = {"effort": self.effort}

        if self.max_tokens > self.STREAMING_THRESHOLD:
            with self.client.messages.stream(**kwargs) as stream:
                response = stream.get_final_message()
        else:
            response = self.client.messages.create(**kwargs)

        text = "".join(block.text for block in response.content if block.type == "text")
        tool_calls = [
            ToolCall(id=block.id, name=block.name, arguments=block.input)
            for block in response.content
            if block.type == "tool_use"
        ]
        usage = Usage(
            input_tokens=response.usage.input_tokens, output_tokens=response.usage.output_tokens
        )
        return ModelResponse(text=text, tool_calls=tool_calls, usage=usage, raw=response)
