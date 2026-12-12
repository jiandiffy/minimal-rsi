"""Behavior checks for recorded decisions, prompt masking and metric isolation."""

import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from agent import agent_loop, mask_rules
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

    @staticmethod
    def records():
        return [json.loads(line) for line in Path("evidence/42.jsonl").read_text().splitlines()]


if __name__ == "__main__":
    unittest.main()
