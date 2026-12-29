"""PERCEPTION — derivative estimation from noisy observations.

Two strategies (per blueprint):
  1. numerical differentiation (central differences / Savitzky-Golay)
  2. neural representation  g_theta(t) -> dx/dt via autodiff (optional torch)
"""

from __future__ import annotations

import numpy as np
from scipy.signal import savgol_filter


def finite_difference(t: np.ndarray, X: np.ndarray, edge_order: int = 2) -> np.ndarray:
    """Central-difference derivative estimates. Sensitive to noise."""
    t = np.asarray(t, dtype=float)
    X = np.asarray(X, dtype=float)
    dX = np.empty_like(X)
    for j in range(X.shape[1]):
        dX[:, j] = np.gradient(X[:, j], t, edge_order=edge_order)
    return dX


def savgol_derivative(t: np.ndarray, X: np.ndarray, window: int = 11,
                      polyorder: int = 3, deriv: int = 1, delta: float | None = None) -> np.ndarray:
    """Smoothed derivative via Savitzky-Golay filtering.

    `window` must be odd and <= n_points. `delta` defaults to mean dt.
    """
    t = np.asarray(t, dtype=float)
    X = np.asarray(X, dtype=float)
    n = len(t)
    window = min(window, n if n % 2 == 1 else n - 1)
    if window <= polyorder:
        window = polyorder + 2 + (polyorder % 2 == 0)
    if delta is None:
        delta = float(np.mean(np.diff(t)))
    dX = np.empty_like(X)
    for j in range(X.shape[1]):
        dX[:, j] = savgol_filter(X[:, j], window, polyorder,
                                 deriv=deriv, delta=delta, mode="interp")
    return dX


def estimate(t: np.ndarray, X: np.ndarray, method: str = "savgol",
             **kwargs) -> np.ndarray:
    if method == "central":
        return finite_difference(t, X, edge_order=kwargs.get("edge_order", 2))
    if method == "savgol":
        return savgol_derivative(t, X, **kwargs)
    raise ValueError(f"unknown derivative method '{method}'")


def dataset_derivatives(dataset, method: str = "savgol", **kwargs):
    """Per-trajectory derivative estimates -> (X_all, dX_all) arrays."""
    Xs, dXs = [], []
    for tr in dataset.trajectories:
        dX = estimate(tr.t, tr.X, method=method, **kwargs)
        Xs.append(tr.X)
        dXs.append(dX)
    return np.vstack(Xs), np.vstack(dXs)
