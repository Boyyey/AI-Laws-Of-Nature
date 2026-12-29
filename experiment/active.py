"""EXPERIMENT — active experiment selection.

Given competing discovered models, find the initial condition / operating
region where their predictions diverge most — that is where a new
observation carries the most information.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.integrate import solve_ivp

from symbolica import equation_rhs_point
from symbolica.sindy import DiscoveredEquation


@dataclass
class ExperimentProposal:
    description: str
    initial_state: np.ndarray
    predicted_divergence: float
    model_a_summary: str
    model_b_summary: str


def _rollout(equations: list[DiscoveredEquation], x0: np.ndarray,
             t_span: tuple[float, float], n: int = 200) -> np.ndarray:
    import warnings
    t_eval = np.linspace(*t_span, n)
    with warnings.catch_warnings():
        # divergent candidate models are EXPECTED during experiment search
        warnings.simplefilter("ignore")
        sol = solve_ivp(lambda t, x: equation_rhs_point(equations, x), t_span,
                        x0, t_eval=t_eval, method="LSODA",
                        rtol=1e-7, atol=1e-9)
    X = sol.y.T
    if (not sol.success) or not np.all(np.isfinite(X)):
        return np.full((n, len(x0)), np.nan)
    return X


def propose_experiment(model_a: list[DiscoveredEquation],
                       model_b: list[DiscoveredEquation],
                       bounds: tuple[np.ndarray, np.ndarray],
                       t_span: tuple[float, float] = (0.0, 10.0),
                       n_candidates: int = 200, seed: int = 0
                       ) -> ExperimentProposal:
    """Search initial conditions for max predictive divergence."""
    rng = np.random.default_rng(seed)
    lo, hi = bounds
    dim = len(lo)
    best_div, best_x0 = -1.0, None
    for _ in range(n_candidates):
        x0 = rng.uniform(lo, hi)
        try:
            A = _rollout(model_a, x0, t_span)
            B = _rollout(model_b, x0, t_span)
            if not (np.all(np.isfinite(A)) and np.all(np.isfinite(B))):
                continue
            div = float(np.mean(np.abs(A - B)))
        except Exception:
            continue
        if div > best_div:
            best_div, best_x0 = div, x0
    if best_x0 is None:
        return ExperimentProposal("no stable divergent region found",
                                  np.zeros(dim), 0.0, "", "")
    return ExperimentProposal(
        description=(f"Initialize system at x0={np.round(best_x0, 4).tolist()} "
                     f"and observe for t in {t_span}; models diverge by "
                     f"{best_div:.3g} on average."),
        initial_state=best_x0,
        predicted_divergence=best_div,
        model_a_summary="; ".join(e.expression_str() for e in model_a),
        model_b_summary="; ".join(e.expression_str() for e in model_b),
    )
