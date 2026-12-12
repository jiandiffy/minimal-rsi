"""Rebuild or verify the complete Harness-only experiment."""

import argparse
import csv
from io import StringIO
import json
from pathlib import Path

import numpy as np

from agent import DEFAULT, Rules, evaluate
from improve import CHECKPOINTS, ROUNDS, evolve
from tracking import CELLS, measure, tasks

# Same number of candidate evaluations as the editor. No diagnostics affect this grid.
GRID = [(f"P{i}R", f"P{j}S") for i in (4, 8, 12) for j in (16, 20, 24, 28)]


def as_csv(rows: list[dict]) -> str:
    """Serialize with stable decimal precision and LF line endings."""
    text = StringIO()
    writer = csv.DictWriter(text, fieldnames=rows[0], lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
    return text.getvalue()


def fixed_pair() -> tuple[Rules, str]:
    """Select one unconditional tool pair on validation data, before opening test."""
    data = tasks("validation")
    rows = []
    for pair in GRID:
        result = evaluate(data, dict.fromkeys(CELLS, pair))
        rows.append({"first": pair[0], "second": pair[1], "validation_mrad": result["mean"]})
    idx = int(np.argmin([r["validation_mrad"] for r in rows]))
    return dict.fromkeys(CELLS, GRID[idx]), as_csv(rows)


def swapped_control(test, pairs: list[tuple[str, str]]) -> list[dict]:
    """Post-hoc control: exchange tool pairs between neighbors without changing counts."""
    adjacent = [pairs[i ^ 1] for i in range(len(pairs))]
    names = [["P0R"]*len(pairs), *map(list, zip(*adjacent))]
    errors = np.stack([measure(test, tools).error for tools in names])
    selected = [names[slot][i] for i, slot in enumerate(errors.argmin(axis=0))]
    exam = measure(test, selected, exam=True)
    return [{"task": i, "donor": i ^ 1, "first": pair[0], "second": pair[1],
             "chosen": selected[i], "three_mrad": round(float(exam.error[i]*1000), 6)}
            for i, pair in enumerate(adjacent)]


def score(history: list[Rules]) -> dict[str, str]:
    """Evaluate frozen versions with new contexts on identical held-out tasks."""
    if len(history) != ROUNDS + 1:
        raise ValueError("finish all edits before scoring")
    fixed, grid = fixed_pair()
    test = tasks("test")
    count = len(test.amp)
    base = measure(test, ["P0R"] * count, exam=True).error * 1000
    summary, episodes = [], []
    previous = None
    for name, rules in [*enumerate(history), ("grid", fixed)]:
        run = evaluate(test, rules)
        scores = run["error"] * 1000
        cells = run["probe"].cells()
        pairs = [rules.get(key, DEFAULT) for key in cells]
        if name == ROUNDS:
            swapped = swapped_control(test, pairs)
        # Reconstruct the two-probe choice for a separate budget comparison.
        first = [pair[0] for pair in pairs]
        better = measure(test, first).error < run["probe"].error
        winner = [n if b else "P0R" for n, b in zip(first, better, strict=True)]
        two = measure(test, winner, exam=True).error * 1000
        summary.append({"version": name, "one_mrad": round(float(base.mean()), 6),
                        "two_mrad": round(float(two.mean()), 6), "three_mrad": run["mean"],
                        "p90_mrad": round(float(np.quantile(scores, .9)), 6),
                        "under_40": int((scores < 40).sum())})
        if name in CHECKPOINTS or name == "grid":
            for j in range(count):
                episodes.append({"version": name, "task": j, "cell": cells[j],
                                 "first": first[j], "second": pairs[j][1],
                                 "chosen": run["chosen"][j],
                                 "one_mrad": round(float(base[j]), 6),
                                 "two_mrad": round(float(two[j]), 6),
                                 "three_mrad": round(float(scores[j]), 6)})
            if previous is not None and name != "grid":
                print(f"Stage {name}: better {int((scores < previous).sum())}, "
                      f"worse {int((scores > previous).sum())}")
            previous = scores
    return {"swapped.csv": as_csv(swapped), "summary.csv": as_csv(summary), "episodes.csv": as_csv(episodes),
            "grid.csv": grid, "versions.json": json.dumps(history, indent=2)+"\n"}


def run(folder: Path, *, replay: bool) -> None:
    """Generate new evidence or detect divergence in a stored run."""
    if not replay:
        folder.mkdir(parents=True, exist_ok=False)
    history = evolve(folder, replay=replay)
    for filename, content in score(history).items():
        path = folder / filename
        if replay:
            if path.read_text() != content:
                raise ValueError(f"mismatch in {filename}")
        else:
            path.write_text(content)
    print("Verified." if replay else "Experiment complete.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["live", "verify"])
    parser.add_argument("folder", type=Path)
    args = parser.parse_args()
    run(args.folder, replay=args.action == "verify")
