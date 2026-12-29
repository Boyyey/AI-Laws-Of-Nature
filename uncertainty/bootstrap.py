"""UNCERTAINTY — bootstrap stability and coefficient distributions."""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass, field

import numpy as np

from symbolica.sindy import SINDyDiscovery, DiscoveredEquation


@dataclass
class BootstrapResult:
    """Stability analysis: how often each term appears across resamples."""

    term_frequency: dict[str, float]          # term_name -> fraction of fits containing it
    coefficient_samples: dict[str, list[float]] = field(default_factory=dict)
    n_bootstrap: int = 0
    per_state: dict[str, dict[str, float]] = field(default_factory=dict)


def bootstrap_sindy(X: np.ndarray, dX: np.ndarray, state_names: list[str],
                    sindy: SINDyDiscovery | None = None, n_boot: int = 20,
                    sample_frac: float = 0.8, seed: int = 0) -> BootstrapResult:
    """Resample observations (with replacement) and refit SINDy.

    Terms that recur across resamples are more likely to be real structure.
    """
    sindy = sindy or SINDyDiscovery()
    rng = np.random.default_rng(seed)
    n = X.shape[0]
    size = max(10, int(n * sample_frac))

    term_counts: list[Counter] = [Counter() for _ in state_names]
    coef_samples: dict[str, list[float]] = {}

    for _ in range(n_boot):
        idx = rng.choice(n, size=size, replace=True)
        eqs, _ = sindy.fit(X[idx], dX[idx], state_names)
        for j, eq in enumerate(eqs):
            for t in eq.terms:
                term_counts[j][t.name] += 1
                coef_samples.setdefault(f"{state_names[j]}::{t.name}", []).append(t.coef)

    per_state = {}
    for j, s in enumerate(state_names):
        per_state[s] = {k: v / n_boot for k, v in term_counts[j].items()}

    return BootstrapResult(
        term_frequency={k: v / n_boot for k, v in
                        {f"{state_names[j]}::{k}": v
                         for j, cnt in enumerate(term_counts) for k, v in cnt.items()}.items()},
        coefficient_samples=coef_samples,
        n_bootstrap=n_boot,
        per_state=per_state,
    )


def coefficient_summary(result: BootstrapResult) -> dict[str, dict]:
    """mean/std/min/max for each discovered coefficient."""
    out = {}
    for key, vals in result.coefficient_samples.items():
        arr = np.asarray(vals)
        if arr.size == 0:
            continue
        out[key] = {
            "mean": float(arr.mean()),
            "std": float(arr.std()),
            "min": float(arr.min()),
            "max": float(arr.max()),
            "n": int(arr.size),
        }
    return out
