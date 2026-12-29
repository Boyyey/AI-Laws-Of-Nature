"""SINDy for maps — discrete-time dynamics discovery.

For sampled data, learning the flow MAP is often far better than learning
the ODE right-hand side:

    x[n+1] = F(x[n])  =  Theta(x[n]) @ Xi

Same sparse-regression machinery as SINDy, different target. Evaluation is
one-step-ahead prediction (rollouts on chaos diverge regardless of model
quality — the predictability horizon is a property of the system).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .library import build_library
from .sindy import stlsq, DiscoveredEquation, DiscoveredTerm


@dataclass
class MapResult:
    equations: list[DiscoveredEquation]
    one_step_r2: list[float]
    one_step_rmse: float
    n_terms: int


def discover_map(X: np.ndarray, state_names: list[str],
                 degree: int = 2, alpha: float = 0.01,
                 threshold: float = 0.05, include_trig: bool = False,
                 include_exp: bool = False) -> tuple[list[DiscoveredEquation], object]:
    """Fit x[n+1] = Theta(x[n]) Xi. X: (n, d) consecutive samples."""
    X = np.asarray(X, dtype=float)
    X_in, X_out = X[:-1], X[1:]
    lib = build_library(X_in, state_names, degree=degree,
                        include_trig=include_trig, include_exp=include_exp)
    Xi_norm = stlsq(lib.Theta, X_out, alpha=alpha, threshold=threshold)
    Xi_raw = Xi_norm / lib.scales[:, None]

    equations = []
    for j, sname in enumerate(state_names):
        terms = [DiscoveredTerm(lib.names[k], float(Xi_raw[k, j]))
                 for k in range(lib.n_terms) if abs(Xi_raw[k, j]) > 1e-8]
        pred = lib.Theta @ Xi_norm[:, j]
        ss_res = float(np.sum((X_out[:, j] - pred) ** 2))
        ss_tot = float(np.sum((X_out[:, j] - X_out[:, j].mean()) ** 2))
        r2 = 1 - ss_res / ss_tot if ss_tot > 0 else 0.0
        equations.append(DiscoveredEquation(
            state_name=sname, terms=terms, r_squared=r2,
            library_names=lib.names, coef_vector=Xi_raw[:, j].copy()))
    return equations, lib


def one_step_score(equations: list[DiscoveredEquation],
                   X: np.ndarray) -> tuple[float, float]:
    """One-step-ahead R²/RMSE of the discovered map on data X (n, d)."""
    from .eval_terms import eval_term
    X = np.asarray(X, dtype=float)
    X_in, X_out = X[:-1], X[1:]
    preds = np.zeros_like(X_out)
    for j, eq in enumerate(equations):
        col = np.zeros(len(X_in))
        for t in eq.terms:
            col += t.coef * eval_term(t.name, X_in)
        preds[:, j] = col
    ss_res = float(np.sum((X_out - preds) ** 2))
    ss_tot = float(np.sum((X_out - X_out.mean(axis=0)) ** 2))
    rmse = float(np.sqrt(np.mean((X_out - preds) ** 2)))
    return (1 - ss_res / ss_tot if ss_tot > 0 else 0.0), rmse


def rollout_map(equations: list[DiscoveredEquation], x0: np.ndarray,
                n_steps: int) -> np.ndarray:
    """Iterate the discovered map n_steps times from x0."""
    from .eval_terms import eval_term
    x = np.asarray(x0, dtype=float).copy()
    out = np.zeros((n_steps + 1, len(x)))
    out[0] = x
    for i in range(n_steps):
        x_new = np.empty_like(x)
        Xrow = x[None, :]
        for j, eq in enumerate(equations):
            val = 0.0
            for t in eq.terms:
                val += t.coef * float(eval_term(t.name, Xrow)[0])
            x_new[j] = val
        x = x_new
        out[i + 1] = x
    return out
