"""The propose, check, correct loop, run offline with a scripted model.

    python -m examples.agent_loop

The "model" first draws two side seams of different lengths. The check names
the fault, the model corrects it, and the run stops as soon as it passes.
Swap in a real one with agent.providers.build_provider(name, model, api_key).
"""
import math

from agent.harness import Harness
from agent.providers.base import ModelResponse, Provider, ToolCall
from agent.tools import Tool, ToolRegistry, ToolResult


class CheckSeam(Tool):
    name = "check_seam"
    description = "Check that two edges sewn together have the same length."
    parameters = {"type": "object", "properties": {
        "front": {"type": "array", "description": "two [x, y] points in cm"},
        "back": {"type": "array", "description": "two [x, y] points in cm"}},
        "required": ["front", "back"]}

    def run(self, front, back):
        a, b = math.dist(*front), math.dist(*back)
        if abs(a - b) > 0.3:
            return ToolResult("", error=f"front side is {a:.1f}cm but back side is {b:.1f}cm: "
                                        "they are sewn together. Change only the back.")
        return ToolResult(f"PASS: both sides are {a:.1f}cm")


class ScriptedModel(Provider):
    def __init__(self):
        super().__init__("scripted", "")
        self.turn = 0

    def generate(self, messages, tools=None):
        self.turn += 1
        back_top = 57.0 if self.turn == 1 else 60.0
        text = "Drafting both side seams." if self.turn == 1 else "Lengthening the back."
        return ModelResponse(text, [ToolCall(str(self.turn), "check_seam", {
            "front": [[31, 15], [18, 60]], "back": [[31, 15], [18, back_top]]})])


def run(verbose=True):
    h = Harness(ScriptedModel(), ToolRegistry([CheckSeam()]),
                done_when=lambda name, result: result.startswith("PASS"))
    return h.run("You draft sewing patterns.", "Draft a skirt.", verbose=verbose), h.turns


if __name__ == "__main__":
    print(run()[0])
