"""Run live Luna trials or independently rescore recorded model proposals."""

import argparse
import csv
from io import StringIO
from pathlib import Path

from agent import agent_loop
from joint import make_batch, rollout

SEEDS = (42, 43, 44)


def score(seed: int, masked: bool, history: list[dict]) -> list[dict]:
    """Open the held-out splits after the full sequence has been frozen."""
    batches = {name: make_batch(seed, name) for name in ("test", "stress")}
    rows = []
    for index, observation in enumerate(history):
        weights = observation["policy"]["weights"]
        metrics = {key: round(rollout(batch, weights)["rmse"], 9)
                   for key, batch in batches.items()}
        rows.append({"variant": "masked" if masked else "full", "seed": seed,
                     "round": index, "valid": observation["valid"], **metrics})
    return rows


def collect(folder: Path, *, replay: bool) -> str:
    """Keep evaluation outside the model loop and return the paired CSV."""
    frozen = []
    for masked in (False, True):
        base = folder / "masked" if masked else folder
        for seed in SEEDS:
            path = base / f"{seed}.jsonl"
            chain = agent_loop(seed, path, replay=replay, masked=masked)
            frozen.append((seed, masked, chain))
    rows = [row for run in frozen for row in score(*run)]
    output = StringIO()
    writer = csv.DictWriter(output, fieldnames=rows[0], lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
    return output.getvalue()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["live", "verify"])
    parser.add_argument("folder", type=Path)
    args = parser.parse_args()
    summary = args.folder / "summary.csv"
    if args.action == "live":
        args.folder.mkdir(parents=True, exist_ok=False)
        (args.folder / "masked").mkdir()
        summary.write_text(collect(args.folder, replay=False))
    else:
        if collect(args.folder, replay=True) != summary.read_text():
            raise ValueError("held-out scores do not match summary.csv")
        print("All six Luna transcripts and all held-out scores verified.")
