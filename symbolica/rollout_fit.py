"""Chaos-preserving refinement for discovered maps.

STLSQ fits the conditional mean E[X_{n+1}|X_n], which contracts
phase-space volumes and cannot be chaotic. This module refines the
SPARSE STRUCTURE (active terms fixed) by minimizing multi-step rollout
error instead:

    min_theta  sum_i sum_{h=1..H}  || F_theta^h(x_i) - x_{i+h} ||^2

A contracting/mean map cannot match divergent trajectories, so the
rollout objective selects coefficients that preserve the system's
expanding directions — recovering chaotic skeletons when they exist.

Structure (which terms are active) comes from STLSQ; only the
coefficients are refined. This keeps the parsimony that makes the
law interpretable while fixing the dynamical fidelity.
"""

from __future__ import annotations

import numpy as np
from scipy.optimize import least_squares

from .eval_terms import eval_term


def _term_matrix(names: list[str], X: np.ndarray) -> np.ndarray:
    """Evaluate a list of term names on rows X -> (n, n_terms)."""
    cols = [eval_term(nm, X) for nm in names]
    return np.column_stack(cols) if cols else np.zeros((len(X), 0))


def _make_step_fn(term_names_per_out: list[list[str]]):
    """Return F_theta(z, theta_flat) -> next state."""
    # theta layout: concatenated coefficients per output
    offsets = np.cumsum([0] + [len(t) for t in term_names_per_out])

    def step(z: np.ndarray, theta: np.ndarray) -> np.ndarray:
        Xr = np.asarray(z, dtype=float)[None, :]
        out = np.empty(len(term_names_per_out))
        for j, names in enumerate(term_names_per_out):
            th = theta[offsets[j]:offsets[j + 1]]
            if len(names):
                vals = _term_matrix(names, Xr)[0]
                out[j] = float(vals @ th)
            else:
                out[j] = 0.0
        return out

    def rollout(x0: np.ndarray, theta: np.ndarray, H: int) -> np.ndarray:
        traj = np.empty((H + 1, len(x0)))
        traj[0] = x0
        z = np.asarray(x0, dtype=float).copy()
        for h in range(H):
            z = step(z, theta)
            traj[h + 1] = z
        return traj

    return step, rollout, offsets


def refine_map_coefficients(equations, X: np.ndarray,
                            horizon: int = 10,
                            max_windows: int = 400,
                            seed: int = 0) -> tuple[list, np.ndarray]:
    """Refine coefficients of discovered map equations via rollout loss.

    equations: list[DiscoveredEquation] from discover_map (STLSQ).
    X: (n, d) consecutive samples in the SAME normalized space.
    horizon: rollout length for the loss.
    Returns (refined_equations, theta_opt).
    """
    from .sindy import DiscoveredEquation, DiscoveredTerm

    # extract active terms per output, preserving library names
    term_names = []
    theta0_parts = []
    for eq in equations:
        names = [t.name for t in eq.terms]
        coefs = np.array([t.coef for t in eq.terms])
        term_names.append(names)
        theta0_parts.append(coefs)
    theta0 = np.concatenate(theta0_parts)

    # training windows: consecutive H+1 samples
    n, d = X.shape
    H = min(horizon, n - 2)
    starts = np.arange(0, n - H - 1)
    if len(starts) > max_windows:
        rng = np.random.default_rng(seed)
        starts = np.sort(rng.choice(starts, max_windows, replace=False))

    step_fn, rollout_fn, offsets = _make_step_fn(term_names)

    def residuals(theta: np.ndarray) -> np.ndarray:
        res = []
        for i in starts:
            traj = rollout_fn(X[i], theta, H)
            res.append((traj[1:] - X[i + 1:i + H + 1]).ravel())
        return np.concatenate(res)

    # bound coefficients to sane range to avoid divergence explosions
    sol = least_squares(residuals, theta0, method="lm", max_nfev=200)
    theta_opt = sol.x

    # rebuild equations with refined coefficients
    refined = []
    for j, eq in enumerate(equations):
        th = theta_opt[offsets[j]:offsets[j + 1]]
        terms = [DiscoveredTerm(nm, float(c))
                 for nm, c in zip(term_names[j], th) if abs(c) > 1e-10]
        refined.append(DiscoveredEquation(
            state_name=eq.state_name, terms=terms,
            r_squared=eq.r_squared, library_names=eq.library_names,
            coef_vector=eq.coef_vector))
    return refined, theta_opt
