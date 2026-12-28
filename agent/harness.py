"""The agent loop: generate, run the tools asked for, repeat.

It knows nothing about any one model or task. Providers translate the
messages, tools do the work, and `done_when` ends the run as soon as a check
passes, because extra turns lead models to rewrite correct work.
"""
from __future__ import annotations

from typing import Callable

from agent.pricing import estimate_cost
from agent.providers.base import Message, Provider
from agent.tools import ToolRegistry


def _short(text: str, limit: int = 200) -> str:
    t = " ".join((text or "").split())
    return t if len(t) <= limit else t[:limit] + "..."


class Harness:
    def __init__(self, provider: Provider, tools: ToolRegistry | None = None,
                 max_turns: int = 8,
                 done_when: Callable[[str, str], bool] | None = None):
        self.provider = provider
        self.tools = tools or ToolRegistry()
        self.max_turns = max_turns
        self.done_when = done_when      # (tool name, result) -> stop here?
        self.turns = 0
        self.input_tokens = self.output_tokens = self.cached_tokens = 0
        self.cost: float | None = 0.0   # None once a turn has no known price

    def _count(self, usage) -> None:
        self.input_tokens += usage.input_tokens
        self.output_tokens += usage.output_tokens
        self.cached_tokens += usage.cached_input_tokens
        cost = usage.cost
        if cost is None:
            cost = estimate_cost(self.provider.model, usage.input_tokens,
                                 usage.output_tokens, usage.cached_input_tokens,
                                 usage.cache_write_tokens)
        self.cost = None if cost is None or self.cost is None else self.cost + cost

    def run(self, system: str, user: str, images: list[str] | None = None,
            verbose: bool = True) -> str:
        messages = [Message(role="system", content=system)] if system else []
        messages.append(Message(role="user", content=user, images=list(images or [])))

        for self.turns in range(1, self.max_turns + 1):
            reply = self.provider.generate(messages, tools=self.tools.schemas() or None)
            self._count(reply.usage)
            if verbose:
                print(f"[turn {self.turns}] {_short(reply.text)}")
            if not reply.tool_calls:
                return reply.text

            messages.append(Message(role="assistant", content=reply.text,
                                    tool_calls=reply.tool_calls))
            finished = None
            for call in reply.tool_calls:
                tool = self.tools.get(call.name)
                if verbose:
                    print(f"  {call.name} ...")
                if tool is None:
                    text, failed = f"Unknown tool: {call.name}", True
                else:
                    result = tool.run(**call.arguments)
                    text, failed = result.error or result.output, bool(result.error)
                if verbose:
                    print(f"  {'error' if failed else 'ok'}: {_short(text)}")
                messages.append(Message(role="tool", content=text, tool_call_id=call.id))
                if not failed and self.done_when and self.done_when(call.name, text):
                    finished = text
            if finished is not None:
                return finished
        return "Max turns reached without a final answer."
