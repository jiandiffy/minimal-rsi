"""Behavior checks for recorded decisions, prompt masking and metric isolation."""

import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from agent import Variant, agent_loop, context, mask_rules
from luna import parse


class AgentTests(unittest.TestCase):
    def test_invalid_proposals(self):
        for weights in ([], [0]*5, [13]*6, [float("nan")]*6, [True]*6):
            with self.subTest(weights=weights), self.assertRaises(ValueError):
                parse(json.dumps(dict(action="trial", weights=weights, rule="update")))

    def test_ties_leave_both_fields_unchanged(self):
        tie = json.dumps(dict(action="trial", weights=[0]*6, rule="discard this"))
        stop = json.dumps(dict(action="finish", weights=[], rule="done"))
        with TemporaryDirectory() as tmp, patch("agent.read_reply", side_effect=[tie]*8+[stop]):
            chain = agent_loop(42, Path(tmp)/"tie.jsonl")
            self.assertEqual(chain, [chain[0]]*9)

    def test_mask_preserves_numbers_and_source(self):
        records = self.records()
        first = records[0]
        call = {"arguments": json.loads(first["reply"])}
        source = [first["system"], first["input"], {"role": "assistant", "tool_calls": [call]},
                  first["output"]]
        hidden = mask_rules(source)
        self.assertNotIn(call["arguments"]["rule"], str(hidden))
        self.assertEqual(hidden[-1]["content"]["trial"]["signal"],
                         source[-1]["content"]["trial"]["signal"])
        self.assertEqual(call["arguments"]["rule"], json.loads(first["reply"])["rule"])

    def test_mutation_and_truncation_are_detected(self):
        with TemporaryDirectory() as tmp:
            path = Path(tmp)/"changed.jsonl"
            records = self.records()
            records[0]["output"]["content"]["accepted"] = False
            for changed in (records, records[:-1]):
                path.write_text("".join(json.dumps(r)+"\n" for r in changed))
                with self.assertRaises(ValueError):
                    agent_loop(42, path, replay=True)

    def test_agent_does_not_request_test_episodes(self):
        from joint import make_batch
        with patch("agent.make_batch", wraps=make_batch) as make:
            agent_loop(42, Path("evidence/42.jsonl"), replay=True)
            self.assertEqual([c.args[1] for c in make.call_args_list], ["train", "valid"])

    def test_filter_hides_all_signals_even_when_trial_is_incumbent(self):
        first = self.records()[0]
        result = first["output"]["content"]
        result["trial"] = result["incumbent"]
        source = [first["system"], first["input"], first["output"]]
        visible = context(source, Variant.NO_SIGNAL)
        self.assertNotIn('"signal":', json.dumps(visible))
        self.assertIn("signal", result["incumbent"])
        self.assertEqual(visible[-1]["content"]["trial"]["valid"], result["trial"]["valid"])

    def test_current_only_exposes_the_incumbent(self):
        first = self.records()[0]
        messages = context([first["system"], first["input"], first["output"]], Variant.CURRENT)
        self.assertEqual(len(messages), 2)
        self.assertEqual(set(messages[1]["content"]), {"incumbent", "remaining"})
        self.assertEqual(messages[1]["content"]["remaining"], 7)

    def test_branch_cannot_substitute_an_independent_first_proposal(self):
        with self.assertRaisesRegex(ValueError, "mismatch at turn 1"):
            agent_loop(42, Path("evidence/masked.jsonl"), replay=True,
                       variant=Variant.MASKED, first=self.records()[1]["reply"])

    @staticmethod
    def records():
        return [json.loads(line) for line in Path("evidence/42.jsonl").read_text().splitlines()]


if __name__ == "__main__":
    unittest.main()
