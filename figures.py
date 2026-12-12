"""Draw the paper figures from verified Luna proposals and the paired test tasks."""

import csv
from pathlib import Path
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from experiment import LOADS, Variant, collect, paired_errors
from joint import DT, STEPS

BLUE, RED, GREEN, BLACK = "#145788", "#B94521", "#167662", "#292929"
LABELS = ("Full", "No rule text", "No direction", "Current only")
STYLES = ("o-", "s--", "^:", "D-.")
COLORS = (BLUE, RED, GREEN, BLACK)
plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False,
                     "lines.linewidth": 1.55, "lines.markersize": 4, "legend.frameon": False,
                     "axes.grid": True, "axes.axisbelow": True, "grid.color": "#e2e5e8"})


def save(fig, folder: Path, name: str) -> None:
    """Keep the image width fixed so legends stay legible in print."""
    fig.savefig(folder / f"{name}.png", dpi=320, facecolor="white")
    plt.close(fig)


def progression(rows: list[dict], folder: Path) -> None:
    """Draw the four measured curves with a common first proposal."""
    fig, ax = plt.subplots(figsize=(6.4, 2.75), layout="constrained")
    for v, name, style, color in zip(Variant, LABELS, STYLES, COLORS, strict=True):
        scores = [float(r["test"])*1000 for r in rows if r["variant"] == v.value]
        ax.plot(range(9), scores, style, color=color, label=name)
    ax.set(xlabel="Round", ylabel="Test RMSE (mrad)", xticks=range(9), ylim=(41, 72))
    ax.legend(loc="lower left", fontsize=9)
    save(fig, folder, "rounds")


def cases(batch, before_error, after_error, feed, reference, folder: Path) -> None:
    """Compare the two largest opposite changes, using zero-based trajectory IDs."""
    delta = np.linalg.norm(after_error, axis=0) - np.linalg.norm(before_error, axis=0)
    time = DT*np.arange(STEPS)
    fig, axes = plt.subplots(2, 2, figsize=(6.4, 4.25), sharex=True, layout="constrained")
    for j, i in enumerate((delta.argmin(), delta.argmax())):
        top, bottom = axes[:, j]
        top.set_title(f"#{i}     $\\omega$ = {batch.omega[i]:.2f} rad/s", fontsize=10)
        top.plot(time, batch.q[:, i], color=BLACK, label="Target", lw=1.3)
        top.plot(time, batch.q[:, i]-before_error[:, i], "--", color=RED, label="PD")
        top.plot(time, batch.q[:, i]-after_error[:, i], ":", color=BLUE, label="Full", lw=2)
        bottom.plot(time, reference[:, i], color=BLACK, label="Required")
        bottom.plot(time, feed[:, i], "--", color=BLUE, label="Learned")
        bottom.set(xlabel="Time (s)", xlim=(0, 3), xticks=[0, 1, 2, 3])
        top.set_ylim(-.94, .94)
    axes[0, 0].set_ylabel("Angle (rad)")
    axes[1, 0].set_ylabel("Torque (N m)")
    for row in range(2):
        handles, labels = axes[row, 0].get_legend_handles_labels()
        fig.legend(handles, labels, loc="outside lower center" if row else "outside upper center",
                   ncol=len(labels), fontsize=9)
    save(fig, folder, "tracking")


def diagnostics(batch, before, after, rows, folder: Path) -> None:
    """Show per-trajectory effects and matched load sensitivity."""
    fig, (a, b) = plt.subplots(1, 2, figsize=(6.4, 2.65), layout="constrained")
    delta = after - before
    a.axhline(0, lw=1, color=BLACK)
    for mask, marker, color in [(delta < 0, "o", BLUE), (delta >= 0, "^", RED)]:
        a.scatter(batch.omega[mask], delta[mask], marker=marker, s=14, c=color)
    a.set(xlabel="Angular frequency (rad/s)", ylabel="Full − PD (mrad)", xticks=[2, 3, 4, 5])
    for i in [0, 1, 8]:
        row = rows[i]
        vals = [row["test"]] + [row[f"load_{d:.2f}"] for d in LOADS[1:]]
        b.plot(LOADS, np.array(vals, float)*1000, STYLES[i % 3], color=(BLACK, RED, BLUE)[i % 3],
               label=("PD", "Round 1", "Full")[i % 3])
    b.set(xlabel="Added inertia (kg m²)", ylabel="Test RMSE (mrad)", xticks=LOADS)
    b.legend(loc="upper left", fontsize=8.5)
    save(fig, folder, "diagnostics")


if __name__ == "__main__":
    root = Path(sys.argv[1])
    reports = collect(root, replay=True)
    for name, content in reports.items():
        if content != (root / name).read_text():
            raise ValueError(f"unverified {name}")
    data = list(csv.DictReader(reports["summary.csv"].splitlines()))
    target = root / "figures"
    target.mkdir(exist_ok=True)
    test, before_error, after_error, ideal, learned = paired_errors(root)
    e0, e8 = [1000*np.sqrt(np.mean(e**2, axis=0)) for e in (before_error, after_error)]
    progression(data, target)
    diagnostics(test, e0, e8, data, target)
    cases(test, before_error, after_error, learned, ideal, target)
