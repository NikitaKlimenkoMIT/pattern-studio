from __future__ import annotations

from dataclasses import dataclass
from typing import Any


@dataclass
class ToolResult:
    output: str
    error: str | None = None


class Tool:
    """Base class for a single agent tool."""

    name: str = ""
    description: str = ""
    parameters: dict[str, Any] = {}

    def run(self, **kwargs: Any) -> ToolResult:
        raise NotImplementedError


class ToolRegistry:
    """Holds the tools available to the loop."""

    def __init__(self, tools: list[Tool] | None = None):
        self._tools = {t.name: t for t in (tools or [])}

    def schemas(self) -> list[dict]:
        return [{"name": t.name, "description": t.description, "parameters": t.parameters}
                for t in self._tools.values()]

    def get(self, name: str) -> Tool | None:
        return self._tools.get(name)
