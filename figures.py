"""Generate three print figures from verified tool calls and fresh simulation replay."""

import csv
import json
from pathlib import Path
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from experiment import CHECKPOINTS, ROUNDS, run
from tracking import DT, simulate, tasks

BLUE, RED, BLACK, GREEN = "#105987", "#B5431B", "#292929", "#10725A"
plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False,
                     "lines.linewidth": 1.55, "lines.markersize": 4, "legend.frameon": False,
                     "axes.grid": True, "axes.axisbelow": True, "grid.color": "#e2e5e8"})


def save(fig, folder: Path, name: str) -> None:
    """Save a white-background PNG at print resolution."""
    fig.savefig(folder / f"{name}.png", dpi=320, facecolor="white")
    plt.close(fig)


def progress(root: Path, folder: Path) -> None:
    """Compare the selected and rejected versions without smoothing the plateaus."""
    initial = json.loads((root/"initial.json").read_text())["task"]["validation_mrad"]
    rows = [json.loads(line)["result"] for line in (root/"edits.jsonl").read_text().splitlines()]
    data = list(csv.DictReader((root/"summary.csv").read_text().splitlines()))
    ticks = np.arange(ROUNDS+1)
    fig, ax = plt.subplots(figsize=(6.4, 2.75), layout="constrained")
    ax.plot(ticks, [initial]+[r["validation_mrad"] for r in rows], "s--", c=GREEN,
            label="Validation")
    ax.plot(ticks, [float(r["three_mrad"]) for r in data[:-1]], "o-", c=BLUE,
            label="Held-out tasks")
    for r in rows:
        if not r["accepted"]:
            ax.scatter(r["round"], r["candidate_mrad"], marker="x", s=45, c=RED)
    ax.scatter([], [], marker="x", c=RED, label="Rejected (validation)")
    ax.set(xlabel="Edit round", ylabel="Mean RMSE (mrad)", xticks=ticks)
    ax.legend(loc="upper right", fontsize=9)
    save(fig, folder, "progress")


def transfer(episodes: dict, folder: Path) -> None:
    """Show the adaptation budget and paired version changes on the same 256 tasks."""
    fig, (a, b) = plt.subplots(1, 2, figsize=(6.4, 2.78), layout="constrained")
    versions = [episodes[str(k)] for k in CHECKPOINTS]
    for k, color, style, rows in zip(CHECKPOINTS, (BLACK, RED, GREEN, BLUE),
                                      ("o-", "s--", "^:", "D-."), versions, strict=True):
        avg = [np.mean([float(r[f"{c}_mrad"]) for r in rows]) for c in ("one", "two", "three")]
        a.plot([1, 2, 3], avg, style, color=color, label=f"H{k}")
    a.set(xlabel="Probes per task", ylabel="Mean RMSE (mrad)", xticks=[1, 2, 3])
    a.legend(loc="upper right", fontsize=8.5)
    for group, color, style in zip(range(4), (BLUE, RED, GREEN, BLACK),
                                    ("o-", "s--", "^:", "D-."), strict=True):
        means = [np.mean([float(r["three_mrad"]) for r in rows[group*64:(group+1)*64]])
                 for rows in versions]
        b.plot(CHECKPOINTS, means, style, color=color, label=f"{group*64}–{(group+1)*64-1}")
    b.set(xlabel="Edit round", xticks=CHECKPOINTS, ylabel="Mean RMSE (mrad)", ylim=(29,62))
    b.legend(loc="upper center", ncol=2, fontsize=8, columnspacing=1)
    save(fig, folder, "transfer")


def cases(episodes: dict, folder: Path) -> None:
    """Plot the largest decrease and increase in held-out phase error."""
    batch = tasks("test")
    before, after = episodes["0"], episodes[str(ROUNDS)]
    _, target, first = simulate(batch, [r["chosen"] for r in before], exam=True)
    _, _, last = simulate(batch, [r["chosen"] for r in after], exam=True)
    change = np.array([float(y["three_mrad"])-float(x["three_mrad"])
                       for x, y in zip(before, after, strict=True)])
    fig, axes = plt.subplots(2, 2, figsize=(6.4, 4), sharex=True, layout="constrained")
    time = DT*np.arange(len(target))
    for j, i in enumerate((change.argmin(), change.argmax())):
        ax, bx = axes[:, j]
        ax.set_title(f"Task {i}    {before[i]['chosen']} → {after[i]['chosen']}", fontsize=10)
        ax.plot(time, target[:, i], color=BLACK, label="Target")
        for line, color, style, name in [(first, RED, "--", "H0"), (last, BLUE, ":", "H12")]:
            ax.plot(time, line[:, i], style, color=color, label=name, lw=1.8)
            bx.plot(time, 1000*(target-line)[:, i], style, color=color, lw=1.8)
        bx.set(xlabel="Time (s)", xticks=[0, 1, 2, 3], xlim=(0,3))
    axes[0,0].set_ylabel("Angle (rad)")
    axes[1,0].set_ylabel("Error (mrad)")
    fig.legend(*axes[0,0].get_legend_handles_labels(), loc="outside upper center", ncol=3)
    save(fig, folder, "cases")


if __name__ == "__main__":
    root = Path(sys.argv[1])
    run(root, replay=True)
    groups = {}
    for row in csv.DictReader((root/"episodes.csv").read_text().splitlines()):
        groups.setdefault(row["version"], []).append(row)
    dest = root/"figures"
    dest.mkdir(exist_ok=True)
    progress(root, dest)
    transfer(groups, dest)
    cases(groups, dest)
