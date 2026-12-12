"""One joint tracking periodic references. All units are SI."""

from dataclasses import dataclass
import numpy as np

DT, STEPS = 0.01, 300
WIDTH = 6


@dataclass(frozen=True)
class Batch:
    """One column per episode. Only the simulator sees plant parameters."""
    q: np.ndarray
    v: np.ndarray
    acceleration: np.ndarray
    omega: np.ndarray
    features: np.ndarray
    inertia: np.ndarray
    damping: np.ndarray
    gravity: np.ndarray


def make_batch(seed: int, split: str) -> Batch:
    """Generate reproducible, independent episodes for a named split."""
    index, size = {"train": (1, 12), "valid": (2, 16), "test": (3, 64)}[split]
    rng = np.random.default_rng([seed, index])
    amp = rng.uniform(.25, .65, size)
    omega = rng.uniform(2, 5, size)
    angle = np.arange(STEPS)[:, None] * DT * omega + rng.uniform(0, 2*np.pi, size)
    q, v = amp * np.sin(angle), amp * omega * np.cos(angle)
    a = -omega**2 * q
    # Fixed hidden units with two sensitivities per reference signal.
    features = np.tanh(np.stack([q, v/3, a/12, 2*q, v/1.5, a/6], axis=-1))
    inertia = rng.uniform(.7, 1.3, size)
    return Batch(q, v, a, omega, features, inertia, rng.uniform(.2, .8, size),
                 rng.uniform(2, 5, size))


def simulate(batch: Batch, weights: list[float]) -> tuple[np.ndarray, np.ndarray]:
    """Return the angle error and PD correction at each sample, before integration."""
    q, v = batch.q[0].copy(), batch.v[0].copy()
    feedforward = np.sum(batch.features * weights, axis=-1)
    error = np.empty_like(batch.q)
    correction = np.empty_like(batch.q)
    for i in range(STEPS):
        error[i] = batch.q[i] - q
        correction[i] = 45 * error[i] + 9 * (batch.v[i] - v)
        torque = np.clip(correction[i] + feedforward[i], -25, 25)
        v += DT * (torque - batch.damping*v - batch.gravity*np.sin(q)) / batch.inertia
        q += DT * v
    return error, correction


def rollout(batch: Batch, weights: list[float], *, teach: bool = False) -> dict:
    """Measure tracking before each integration step. Optionally return a teaching signal."""
    error, correction = simulate(batch, weights)
    score = float(np.sqrt(np.mean(error**2)))
    if not np.isfinite(score):
        raise ArithmeticError("non-finite tracking error")
    result = {"rmse": score}
    if teach:
        signal = np.mean(batch.features * correction[:, :, None], axis=(0, 1))
        result["signal"] = signal.tolist()
    return result
