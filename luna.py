"""One structured GPT-6-Luna response via the user's authenticated Codex CLI."""

from dataclasses import dataclass
import json
import math
import os
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory

from joint import WIDTH

MODEL, EFFORT = "gpt-6-luna", "none"
FIELDS = {"action": {"type": "string", "enum": ["trial", "finish"]},
          "weights": {"type": "array", "items": {"type": "number"}},
          "rule": {"type": "string"}}
SCHEMA = {"type": "object", "properties": FIELDS, "required": list(FIELDS),
          "additionalProperties": False}


@dataclass(frozen=True)
class Policy:
    """The numerical controller and its persistent proposal instruction."""
    weights: list[float]
    rule: str


def parse(raw: str) -> Policy | None:
    """Reject malformed model output before simulation. No generated code runs."""
    obj = json.loads(raw)
    if not isinstance(obj, dict) or obj.keys() != FIELDS.keys():
        raise ValueError("expected action, weights and rule")
    w, rule = obj["weights"], obj["rule"]
    if not isinstance(rule, str) or not 1 <= len(rule.strip()) <= 400:
        raise ValueError("expected 1 to 400 characters of rule text")
    if obj["action"] == "finish" and w == []:
        return None
    if obj["action"] != "trial" or not isinstance(w, list) or len(w) != WIDTH:
        raise ValueError("expected a six-weight trial or empty finish")
    if any(type(x) not in (float, int) or not -12 <= x <= 12 or not math.isfinite(x)
           for x in w):
        raise ValueError("expected finite weights in [-12, 12]")
    return Policy(w, rule)


def read_reply(messages: list[dict]) -> str:
    """Request inference in a fresh read-only directory, with no project config."""
    env = {k: os.environ[k] for k in ("PATH", "HOME", "TMPDIR", "LANG", "USER")
           if k in os.environ}
    with TemporaryDirectory() as directory:
        schema = Path(directory, "schema.json")
        schema.write_text(json.dumps(SCHEMA))
        cmd = ["codex", "exec", "--ignore-user-config", "--enable", "respect_system_proxy",
               "--ephemeral", "--skip-git-repo-check", "--sandbox", "read-only",
               "-m", MODEL, "-c", f'model_reasoning_effort="{EFFORT}"',
               "--output-schema", str(schema), "--color", "never", "-"]
        proc = subprocess.run(cmd, cwd=directory, env=env, capture_output=True,
                              input=json.dumps(messages, ensure_ascii=False),
                              text=True, timeout=150)
    if proc.returncode:
        raise RuntimeError(f"Codex inference failed ({proc.returncode}): {proc.stderr[-400:]}")
    return proc.stdout.strip()
