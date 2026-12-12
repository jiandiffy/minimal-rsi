"""One structured GPT-6-Luna response via the user's authenticated Codex CLI."""

import json
import os
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory

from tracking import CELLS, TOOLS

MODEL, EFFORT = "gpt-6-luna", "none"
FIELDS = {"cell": {"type": "string", "enum": list(CELLS)},
          "first": {"type": "string", "enum": list(TOOLS)},
          "second": {"type": "string", "enum": list(TOOLS)}}
SCHEMA = {"type": "object", "properties": FIELDS, "required": list(FIELDS),
          "additionalProperties": False}


def parse(raw: str) -> dict:
    """Accept one symbolic rule edit, never executable code or numerical parameters."""
    obj = json.loads(raw)
    if not isinstance(obj, dict) or obj.keys() != FIELDS.keys():
        raise ValueError("expected cell, first and second")
    if any(obj[key] not in field["enum"] for key, field in FIELDS.items()):
        raise ValueError("unknown condition or tool")
    if obj["first"] == obj["second"] or "P0R" in (obj["first"], obj["second"]):
        raise ValueError("both tools must differ from each other and the probe")
    return obj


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
