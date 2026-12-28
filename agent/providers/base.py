from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any


@dataclass
class ToolCall:
    """Provider-agnostic tool call: every provider normalizes to this shape."""

    id: str
    name: str
    arguments: dict[str, Any]


@dataclass
class Message:
    role: str
    content: str
    images: list[str] = field(default_factory=list)
    tool_calls: list[ToolCall] = field(default_factory=list)
    tool_call_id: str | None = None


@dataclass
class Usage:
    input_tokens: int = 0
    output_tokens: int = 0
    cached_input_tokens: int = 0
    cache_write_tokens: int = 0
    cost: float | None = None


@dataclass
class ModelResponse:
    text: str
    tool_calls: list[ToolCall] = field(default_factory=list)
    usage: Usage = field(default_factory=Usage)
    raw: Any = None
    reasoning: str = ""


class Provider(ABC):
    """Common interface every model backend implements.

    Each provider is responsible for translating the normalized Message
    list into its own wire format (including reconstructing tool_use /
    tool_result blocks for Anthropic, or tool_calls / role="tool" for
    OpenAI-style APIs) and for normalizing tool calls back into ToolCall
    on the way out, so the harness never has to know provider differences.
    """

    def __init__(self, model: str, api_key: str):
        self.model = model
        self.api_key = api_key

    @abstractmethod
    def generate(
        self, messages: list[Message], tools: list[dict[str, Any]] | None = None
    ) -> ModelResponse: ...
