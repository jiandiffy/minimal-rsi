"""Luna edits one routing rule per round. Only validation can promote the edit."""

from dataclasses import dataclass
import json
from pathlib import Path

import numpy as np

from agent import Rules, DEFAULT, evaluate
from loop import Call, Done, agent_loop
from luna import EFFORT, MODEL, parse, read_reply
from tracking import tasks

ROUNDS = 12
CHECKPOINTS = (0, 4, 8, 12)
PROMPT = """You edit a robot tracking agent's tool routing table. No shell or outside tools.
Return JSON with exactly cell, first and second. One edit per turn. Aim to minimize
mean per-task RMSE (mrad) on new tasks. No weight, gain or controller changes.
The tracker always runs P0R and measures lag in ticks and amplitude ratio vs target.
For each lag/ratio cell it tries the two tools in that row, keeps the lowest error
of all three, then transfers the chosen tool to another phase of the same motion.
Tool P{n}{suffix} previews n ticks (0,4,8,...40). Choose previews near the measured
lag. Suffix R leaves the reference raw, S uses a 31-sample centered moving average,
L a 57-sample one. Smoothing reduces amplitude by sinc(omega*window*0.01/2),
where sinc(x)=sin(x)/x. Low ratio <1.08, mid [1.08,1.20), high >=1.20.
Use two distinct tools other than P0R. The design table gives cell, count,
mean lag, ratio, angular frequency, current tool pair and mean exam error.
Prioritize cells where a change could remove substantial error across tasks.
An independent validation batch accepts an edit only if overall error drops.
Read history to avoid repeating failed edits. The final test set is unavailable."""


def describe(result: dict, rules: Rules) -> list:
    """Only design tasks expose grouped diagnostics to the editor."""
    probe = result["probe"]
    labels = np.array(probe.cells())
    rows = []
    for key in sorted(set(labels.tolist())):
        keep = labels == key
        rows.append([key, int(keep.sum()), round(float(probe.lag[keep].mean()), 2),
                     round(float(probe.ratio[keep].mean()), 3),
                     round(float(result["omega"][keep].mean()), 2),
                     list(rules.get(key, DEFAULT)),
                     round(float(result["error"][keep].mean()*1000), 3)])
    return rows


@dataclass
class Editor:
    folder: Path
    replay: bool

    def __post_init__(self):
        self.design = tasks("design")
        self.valid = tasks("validation")
        self.rules: Rules = {}
        self.history = [{}]
        self.log = self.folder / "edits.jsonl"
        self.score = evaluate(self.valid, {})["mean"]
        self.records = []
        if self.replay:
            self.records = [json.loads(s) for s in self.log.read_text().splitlines()]
            if len(self.records) != ROUNDS:
                raise ValueError("wrong number of edits")
        else:
            self.log.touch(exist_ok=False)

    def state(self) -> dict:
        result = evaluate(self.design, self.rules)
        return {"round": len(self.history)-1, "validation_mrad": self.score,
                "design": describe({**result, "omega": self.design.omega}, self.rules)}

    def read_reply(self, messages: list[dict]) -> Call | Done:
        k = len(self.history)-1
        if k == ROUNDS:
            return Done({"history": self.history})
        prompt = [{"role": "system", "content": PROMPT}, *messages]
        self.raw = self.records[k]["reply"] if self.replay else read_reply(prompt)
        return Call("edit", parse(self.raw))

    def run_tool(self, call: Call) -> dict:
        if call.name != "edit":
            raise ValueError("only routing edits are allowed")
        k = len(self.history)-1
        edit = call.arguments
        candidate = {**self.rules, edit["cell"]: (edit["first"], edit["second"])}
        value = evaluate(self.valid, candidate)["mean"]
        accept = value < self.score
        if accept:
            self.rules = candidate
            self.score = value
        self.history.append(self.rules.copy())
        obs = {"candidate_mrad": value, "accepted": accept, **self.state()}
        row = {"model": MODEL, "effort": EFFORT, "reply": self.raw, "result": obs}
        if self.replay:
            if row != self.records[k]:
                raise ValueError(f"mismatch at edit {k+1}")
        else:
            with self.log.open("a") as f:
                f.write(json.dumps(row, allow_nan=False)+"\n")
        print(k+1, edit, value, accept, self.score, flush=True)
        return obs


def evolve(folder: Path, *, replay: bool) -> list[Rules]:
    """Keep the initial prompt and all tool results sufficient to reconstruct the run."""
    editor = Editor(folder, replay)
    task = editor.state()
    initial = {"system": PROMPT, "task": task}
    path = folder / "initial.json"
    if replay:
        if json.loads(path.read_text()) != initial:
            raise ValueError("initial prompt mismatch")
    else:
        with path.open("x") as f:
            json.dump(initial, f, indent=2)
            f.write("\n")
    return agent_loop(editor, task, ROUNDS)["history"]
