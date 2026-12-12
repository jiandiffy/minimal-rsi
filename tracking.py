"""Fixed joint, reference processing tools and disjoint simulation tasks."""

from dataclasses import dataclass
import numpy as np

DT = .01
TOOLS = tuple(f"P{n}{k}" for n in range(0, 41, 4) for k in "RSL")
LAG = ("0-5", "6-11", "12-17", "18-23", "24-29", "30+")
AMPLITUDE = ("low", "mid", "high")
CELLS = tuple(f"{l}/{a}" for l in LAG for a in AMPLITUDE)


@dataclass(frozen=True)
class Tasks:
    """One column per joint. The last dimension of phase separates probe and exam."""
    amp: np.ndarray
    omega: np.ndarray
    delay: np.ndarray
    inertia: np.ndarray
    damping: np.ndarray
    gravity: np.ndarray
    phase: np.ndarray


def tasks(split: str) -> Tasks:
    """Fix the dataset and use independent streams for design, selection and final audit."""
    stream, n = {"design": (10, 96), "validation": (11, 96), "test": (12, 256)}[split]
    rng = np.random.default_rng([42, stream])
    return Tasks(rng.uniform(.25, .65, n), rng.uniform(2, 5, n), rng.integers(0, 25, n),
                 rng.uniform(.7, 1.3, n), rng.uniform(.2, .8, n), rng.uniform(2, 5, n),
                 rng.uniform(0, 2*np.pi, (n, 2)))


@dataclass(frozen=True)
class Observation:
    """Per-task error, measured lag in ticks and amplitude ratio."""
    error: np.ndarray
    lag: np.ndarray
    ratio: np.ndarray

    def cells(self) -> list[str]:
        """Quantize measured responses for symbolic tool routing."""
        return [f"{LAG[i]}/{AMPLITUDE[j]}" for i, j in zip(
            np.searchsorted([6, 12, 18, 24, 30], self.lag, side="right"),
            np.searchsorted([1.08, 1.20], self.ratio, side="right"), strict=True)]


def simulate(batch: Tasks, names: list[str], *, exam: bool) -> tuple[np.ndarray, ...]:
    """Return scored samples after a one-second warm-up, with fixed PD gains."""
    if len(names) != len(batch.amp) or any(n not in TOOLS for n in names):
        raise ValueError("one catalog tool required per task")
    preview = np.array([int(n[1:-1]) for n in names])
    half = np.array([{"R": 0, "S": 15, "L": 28}[n[-1]] for n in names])
    omega = batch.omega
    # Exact response of a centered boxcar average on a sinusoidal reference.
    width = 2*half + 1
    x = omega*DT/2
    amplitude = batch.amp*np.sin(width*x)/(width*np.sin(x))
    time = np.arange(-100, 300)[:, None]*DT
    angle = time*omega + batch.phase[:, int(exam)]
    command = angle + (preview-batch.delay)*DT*omega
    target = batch.amp*np.sin(angle)
    r, u = amplitude*np.sin(command), amplitude*omega*np.cos(command)
    q = target[0].copy()
    v = batch.amp*omega*np.cos(angle[0])
    actual = np.empty_like(target)
    for i in range(len(time)):
        actual[i] = q
        torque = np.clip(45*(r[i]-q) + 9*(u[i]-v), -25, 25)
        v += DT*(torque-batch.damping*v-batch.gravity*np.sin(q))/batch.inertia
        q += DT*v
    return angle[100:], target[100:], actual[100:]


def measure(batch: Tasks, names: list[str], *, exam: bool = False) -> Observation:
    """Measure a selected set of commands without exposing the simulator parameters."""
    angle, target, actual = simulate(batch, names, exam=exam)
    error = np.sqrt(np.mean((actual-target)**2, axis=0))
    # Fit q = a*sin(angle) + b*cos(angle) over the scored interval.
    basis = np.stack([np.sin(angle), np.cos(angle)], axis=-1)
    design = basis.transpose(1, 0, 2)
    coeff = np.linalg.pinv(design) @ actual.T[:, :, None]
    a, b = coeff[:, :, 0].T
    return Observation(error, -np.arctan2(b, a)/(batch.omega*DT), np.hypot(a, b)/batch.amp)
