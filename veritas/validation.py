"""VERITAS — independent verification of discovered equations.

Tests: held-out trajectory prediction, structural recovery vs ground truth,
noise robustness, sampling robustness, long-horizon stability.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from scipy.integrate import solve_ivp

from observatory.dataset import ObservationDataset
from symbolica import equation_rhs_point
from symbolica.sindy import DiscoveredEquation


@dataclass
class ValidationReport:
    held_out_rmse: float
    held_out_r2: float
    per_trajectory_rmse: list[float] = field(default_factory=list)
    structural_precision: float = 0.0
    structural_recall: float = 0.0
    structural_f1: float = 0.0
    term_details: dict = field(default_factory=dict)
    failures: list[str] = field(default_factory=list)


def integrate_discovered(equations: list[DiscoveredEquation], x0: np.ndarray,
                         t_span: tuple[float, float], n_points: int,
                         t_eval: np.ndarray | None = None):
    """Roll out the discovered ODE system from x0."""
    rhs = lambda t, x: equation_rhs_point(equations, x)
    if t_eval is None:
        t_eval = np.linspace(t_span[0], t_span[1], n_points)
    import warnings
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        sol = solve_ivp(rhs, t_span, x0, t_eval=t_eval, method="LSODA",
                        rtol=1e-8, atol=1e-10)
    X = sol.y.T
    if (not sol.success) or not np.all(np.isfinite(X)):
        # divergent candidate equation — report as failed rollout
        return sol.t, np.full((len(t_eval), len(x0)), np.nan)
    return sol.t, X


def validate_held_out(equations: list[DiscoveredEquation],
                      test_dataset: ObservationDataset,
                      ) -> tuple[float, float, list[float]]:
    """Predict held-out trajectories from their first observed state."""
    rmses = []
    ss_res_total, ss_tot_total = 0.0, 0.0
    for tr in test_dataset.trajectories:
        try:
            t_pred, X_pred = integrate_discovered(
                equations, tr.X[0], (tr.t[0], tr.t[-1]), tr.n_points,
                t_eval=tr.t)
            if not np.all(np.isfinite(X_pred)):
                rmses.append(float("inf"))
                continue
            err = X_pred - tr.X
            rmse = float(np.sqrt(np.mean(err ** 2)))
            rmses.append(rmse)
            ss_res_total += float(np.sum(err ** 2))
            ss_tot_total += float(np.sum((tr.X - tr.X.mean(axis=0)) ** 2))
        except Exception as e:
            rmses.append(float("inf"))
    rmse_all = float(np.sqrt(np.mean(np.square(
        [r for r in rmses if np.isfinite(r)] or [np.nan]))))
    r2 = 1.0 - ss_res_total / ss_tot_total if ss_tot_total > 0 else 0.0
    return rmse_all, float(r2), rmses


def structural_score(equations: list[DiscoveredEquation],
                     expected_terms: list[list[str]]) -> tuple[float, float, float, dict]:
    """Precision/recall of discovered term sets vs ground-truth term sets."""
    precisions, recalls, details = [], [], {}
    for j, eq in enumerate(equations):
        found = {t.name for t in eq.terms}
        expected = set(expected_terms[j]) if j < len(expected_terms) else set()
        tp = len(found & expected)
        prec = tp / len(found) if found else 0.0
        rec = tp / len(expected) if expected else 0.0
        precisions.append(prec)
        recalls.append(rec)
        details[eq.state_name] = {
            "found": sorted(found), "expected": sorted(expected),
            "missing": sorted(expected - found), "spurious": sorted(found - expected),
        }
    p = float(np.mean(precisions)) if precisions else 0.0
    r = float(np.mean(recalls)) if recalls else 0.0
    f1 = 2 * p * r / (p + r) if (p + r) > 0 else 0.0
    return p, r, f1, details


def noise_robustness(equations: list[DiscoveredEquation],
                     test_dataset: ObservationDataset,
                     noise_levels: list[float], seed: int = 0) -> dict[float, float]:
    """Re-measure held-out RMSE when validation data is noised.

    Note: equations are fixed; this probes sensitivity of the *evaluation*
    and of derivative-based refits done upstream. Here we report how
    prediction error degrades as observation noise grows.
    """
    from observatory.noise import add_gaussian_noise
    rng = np.random.default_rng(seed)
    out = {}
    for sigma in noise_levels:
        noisy = add_gaussian_noise(test_dataset, sigma, rng)
        rmse, _, _ = validate_held_out(equations, noisy)
        out[sigma] = rmse
    return out
