"""CONSTRAINT — conservation laws and physical admissibility checks."""

from __future__ import annotations

import numpy as np


def check_nonnegativity(trajectories_X: list[np.ndarray],
                        state_names: list[str],
                        nonnegative_states: list[str] | None = None) -> dict:
    """Physical quantities like concentrations/populations must stay >= 0."""
    result = {}
    idx = {n: i for i, n in enumerate(state_names)}
    targets = nonnegative_states or state_names
    for name in targets:
        j = idx[name]
        min_val = min(float(np.min(X[:, j])) for X in trajectories_X)
        result[name] = {"min_observed": min_val, "violated": min_val < -1e-9}
    return result


def energy_drift_harmonic(t: np.ndarray, X: np.ndarray, k: float) -> float:
    """For x'' = -k x, energy E = .5 v^2 + .5 k x^2 must be conserved.

    Returns relative drift |E_end - E_start| / |E_start|.
    X columns: [x, v].
    """
    E = 0.5 * X[:, 1] ** 2 + 0.5 * k * X[:, 0] ** 2
    e0 = np.mean(E[: max(3, len(E) // 20)])
    e1 = np.mean(E[-max(3, len(E) // 20):])
    return float(abs(e1 - e0) / max(abs(e0), 1e-12))


def boundedness_check(trajectories_X: list[np.ndarray]) -> dict:
    """Flag trajectories that diverge to non-finite or huge values."""
    out = {}
    for i, X in enumerate(trajectories_X):
        finite = bool(np.all(np.isfinite(X)))
        scale = float(np.max(np.abs(X))) if finite else float("inf")
        out[f"traj_{i}"] = {"finite": finite, "max_abs": scale,
                            "bounded": finite and scale < 1e6}
    return out
