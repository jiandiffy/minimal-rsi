"""The minimal agent starts each task with no memory besides its routing rules."""

from dataclasses import dataclass
import numpy as np

from loop import Call, Done, agent_loop
from tracking import Tasks, measure

DEFAULT = ("P8R", "P20S")
Rules = dict[str, tuple[str, str]]


@dataclass
class Tracker:
    batch: Tasks
    rules: Rules

    def read_reply(self, messages: list[dict]) -> Call | Done:
        """Run a raw probe, then try two tools chosen from its observed response."""
        observations = [m["content"] for m in messages if m["role"] == "tool"]
        if not observations:
            return Call("track", {"names": ["P0R"]*len(self.batch.amp)})
        cells = observations[0].cells()
        if len(observations) < 3:
            slot = len(observations)-1
            names = [self.rules.get(cell, DEFAULT)[slot] for cell in cells]
            return Call("track", {"names": names})
        trials = [m["tool_calls"][0]["arguments"]["names"]
                  for m in messages if m["role"] == "assistant"]
        best = np.argmin([o.error for o in observations], axis=0)
        return Done({"chosen": [trials[i][j] for j, i in enumerate(best)],
                     "probe": observations[0]})

    def run_tool(self, call: Call):
        if call.name != "track":
            raise ValueError("unknown tracking tool")
        return measure(self.batch, **call.arguments)


def evaluate(batch: Tasks, rules: Rules) -> dict:
    """Score the selected tool on another phase, never used for choosing the tool."""
    result = agent_loop(Tracker(batch, rules), {"goal": "minimize joint RMSE"}, 3)
    score = measure(batch, result["chosen"], exam=True)
    return {**result, "error": score.error, "mean": round(float(score.error.mean()*1000), 6)}
