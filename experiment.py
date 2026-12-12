"""Run or verify the single-seed Luna experiment. Aggregate errors use radians."""

import argparse
import csv
from dataclasses import replace
from io import StringIO
import json
from pathlib import Path

import numpy as np

from agent import Variant, agent_loop
from joint import make_batch, rollout, simulate

SEED = 42
LOADS = (0., .25, .5, .75, 1.)


def first_reply(path: Path) -> str:
    """Read the full loop's first proposal for the matched ablations."""
    with path.open() as f:
        return json.loads(next(f))["reply"]


def score(chains: dict[Variant, list[dict]]) -> str:
    """Pair all measurements by trajectory, including the inertia sweep."""
    test = make_batch(SEED, "test")
    loads = [replace(test, inertia=test.inertia+d) for d in LOADS[1:]]
    initial = chains[Variant.FULL][0]["policy"]["weights"]
    baseline, _ = simulate(test, initial)
    baseline_mse = np.mean(baseline**2, axis=0)
    rows = []
    for variant, history in chains.items():
        for index, observation in enumerate(history):
            weights = observation["policy"]["weights"]
            error, _ = simulate(test, weights)
            row = {"variant": variant.value, "seed": SEED, "round": index,
                   "valid": observation["valid"],
                   "test": round(float(np.sqrt(np.mean(error**2))), 9),
                   "mae": round(float(np.mean(np.abs(error))), 9),
                   "peak": round(float(np.max(np.abs(error))), 9),
                   "improved": int(np.sum(np.mean(error**2, axis=0) < baseline_mse))}
            for delta, batch in zip(LOADS[1:], loads, strict=True):
                row[f"load_{delta:.2f}"] = round(rollout(batch, weights)["rmse"], 9)
            rows.append(row)
    output = StringIO()
    writer = csv.DictWriter(output, fieldnames=rows[0], lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
    return output.getvalue()


def paired_errors(folder: Path):
    """Measure both policies on identical tasks and compute reference inverse dynamics."""
    test = make_batch(SEED, "test")
    last = json.loads((folder / "42.jsonl").read_text().splitlines()[-1])
    weights = last["input"]["content"]["incumbent"]["policy"]["weights"]
    before, _ = simulate(test, [0.]*len(weights))
    after, _ = simulate(test, weights)
    ideal = test.inertia*test.acceleration + test.damping*test.v + test.gravity*np.sin(test.q)
    learned = np.sum(test.features * weights, axis=-1)
    return test, before, after, ideal, learned


def episode_data(folder: Path) -> str:
    """Summarize the full loop's gains and losses on every individual trajectory."""
    test, before, after, ideal, learned = paired_errors(folder)
    e0, e8 = [1000*np.sqrt(np.mean(e**2, axis=0)) for e in (before, after)]
    f = StringIO()
    writer = csv.writer(f, lineterminator="\n")
    writer.writerow(["id", "omega", "pd_mrad", "full_mrad", "required_rms_Nm", "feed_rms_Nm"])
    for k, freq in enumerate(test.omega):
        metrics = [freq, e0[k], e8[k], np.mean(ideal[:, k]**2)**.5,
                   np.mean(learned[:, k]**2)**.5]
        writer.writerow([k, *(round(float(x), 8) for x in metrics)])
    return f.getvalue()


def collect(folder: Path, *, replay: bool) -> dict[str, str]:
    """Branch from the full run at round one and score only after every finish."""
    full = folder / "42.jsonl"
    histories = {Variant.FULL: agent_loop(SEED, full, replay=replay)}
    common = first_reply(full)
    for variant in (Variant.MASKED, Variant.NO_SIGNAL, Variant.CURRENT):
        histories[variant] = agent_loop(SEED, folder / f"{variant}.jsonl",
                                        variant=variant, first=common, replay=replay)
    return {"summary.csv": score(histories), "episodes.csv": episode_data(folder)}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["live", "verify"])
    parser.add_argument("folder", type=Path)
    args = parser.parse_args()
    if args.action == "live":
        args.folder.mkdir(parents=True, exist_ok=False)
        for name, content in collect(args.folder, replay=False).items():
            (args.folder / name).write_text(content)
    else:
        for name, content in collect(args.folder, replay=True).items():
            if content != (args.folder / name).read_text():
                raise ValueError(f"held-out scores do not match {name}")
        print("Verified four Luna histories, their shared first proposal and all scores.")
