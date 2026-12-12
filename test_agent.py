"""Checks for the common loop, tool selection and separation of the final tasks."""

import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np

from agent import DEFAULT, Tracker, evaluate
from experiment import GRID, score, swapped_control
from improve import ROUNDS, evolve
from loop import Call, Done, agent_loop
from luna import parse
from tracking import Observation, measure, tasks


class Echo:
    """Stop after one call and return the conversation to the test."""
    def read_reply(self, messages):
        if len(messages) == 1:
            return Call("ping", {})
        return Done({"messages": messages})

    def run_tool(self, call):
        return call.name


class TestLoop(unittest.TestCase):
    def test_matching_tool_id_and_local_history(self):
        for _ in range(2):
            messages = agent_loop(Echo(), {}, 1)["messages"]
            self.assertEqual([m["role"] for m in messages], ["user", "assistant", "tool"])
            self.assertEqual(messages[1]["tool_calls"][0]["id"], messages[2]["tool_call_id"])

    def test_budget_stops_an_extra_call(self):
        with self.assertRaisesRegex(ValueError, "budget"):
            agent_loop(Echo(), {}, 0)

    def test_disallows_numerical_edits_and_unknown_tools(self):
        valid = {"cell": "12-17/high", "first": "P16R", "second": "P16L"}
        self.assertEqual(parse(json.dumps(valid)), valid)
        for change in ({"weights": [1.]}, {"gain": 2}, {"cell": "bad"}, {"first": "P99Z"},
                       {"first": "P0R"}, {"second": "P16R"}):
            with self.assertRaises(ValueError):
                parse(json.dumps({**valid, **change}))

    def test_bin_edges(self):
        obs = Observation(np.zeros(3), np.array([5.99, 6., 30.]), np.array([1., 1.08, 1.2]))
        self.assertEqual(obs.cells(), ["0-5/low", "6-11/mid", "30+/high"])

    def test_fresh_agent_uses_three_probes_without_exam(self):
        data = tasks("design")
        with patch("agent.measure", wraps=measure) as fn:
            result = agent_loop(Tracker(data, {}), {}, 3)
            self.assertEqual(fn.call_count, 3)
            self.assertTrue(all(not c.kwargs.get("exam") for c in fn.call_args_list))
            self.assertEqual(fn.call_args_list[0].kwargs["names"], ["P0R"]*len(data.amp))
            self.assertTrue(set(result["chosen"]) <= {"P0R", *DEFAULT})

    def test_exam_phase_does_not_change_the_chosen_tools(self):
        data = tasks("validation")
        before = evaluate(data, {})
        data.phase[:, 1] += 1
        after = evaluate(data, {})
        self.assertEqual(before["chosen"], after["chosen"])
        self.assertNotEqual(before["mean"], after["mean"])

    def test_no_test_tasks_during_learning_and_rejections_keep_old_rules(self):
        with patch("improve.tasks", wraps=tasks) as draw:
            history = evolve(Path("evidence"), replay=True)
        self.assertEqual([c.args[0] for c in draw.call_args_list], ["design", "validation"])
        self.assertEqual(len(GRID), ROUNDS)
        for k, row in enumerate(Path("evidence/edits.jsonl").read_text().splitlines()):
            event = json.loads(row)
            delta = set(history[k+1].items()) ^ set(history[k].items())
            expected = {parse(event["reply"])["cell"]} if event["result"]["accepted"] else set()
            self.assertEqual({key for key, _ in delta}, expected)

    def test_tampered_measurements_are_detected(self):
        with TemporaryDirectory() as tmp:
            path = Path(tmp)
            (path/"initial.json").write_bytes(Path("evidence/initial.json").read_bytes())
            lines = Path("evidence/edits.jsonl").read_text().splitlines()
            row = json.loads(lines[0])
            row["result"]["candidate_mrad"] = 0
            lines[0] = json.dumps(row)
            (path/"edits.jsonl").write_text("\n".join(lines))
            with self.assertRaisesRegex(ValueError, "edit 1"):
                evolve(path, replay=True)

    def test_swapping_preserves_pair_counts_and_changes_the_recipient(self):
        batch = tasks("design")
        pairs = [DEFAULT, ("P16S", "P20L")] * (len(batch.amp)//2)
        result = swapped_control(batch, pairs)
        assigned = [(row["first"], row["second"]) for row in result]
        self.assertCountEqual(assigned, pairs)
        self.assertTrue(all(a != b for a, b in zip(assigned, pairs)))

    def test_incomplete_history_cannot_trigger_test_scoring(self):
        with self.assertRaisesRegex(ValueError, "finish"):
            score([{}])


if __name__ == "__main__":
    unittest.main()
