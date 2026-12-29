"""Data ingestion: CSV / NumPy -> ObservationDataset."""

from __future__ import annotations

import numpy as np
import pandas as pd

from .dataset import ObservationDataset, Trajectory


def from_csv(path: str, time_col: str = "t", state_cols: list[str] | None = None) -> ObservationDataset:
    df = pd.read_csv(path)
    if state_cols is None:
        state_cols = [c for c in df.columns if c != time_col]
    ds = ObservationDataset(state_names=state_cols)
    ds.add(Trajectory(t=df[time_col].to_numpy(), X=df[state_cols].to_numpy(), state_names=state_cols))
    return ds


def from_arrays(t: np.ndarray, X: np.ndarray, state_names: list[str] | None = None) -> ObservationDataset:
    X = np.asarray(X)
    if X.ndim == 1:
        X = X[:, None]
    names = state_names or [f"x{i}" for i in range(X.shape[1])]
    ds = ObservationDataset(state_names=names)
    ds.add(Trajectory(t=np.asarray(t, dtype=float), X=X, state_names=names))
    return ds


def from_universe(system, n_trajectories: int, t_span, n_points: int,
                  noise_sigma: float = 0.0, seed: int = 0):
    """Generate observations from a hidden universe system."""
    from universe.systems import simulate

    rng = np.random.default_rng(seed)
    ds = ObservationDataset(state_names=list(system.state_names))
    for i in range(n_trajectories):
        x0 = system.sample_ic(rng)
        t, X = simulate(system, x0, t_span, n_points,
                        noise_sigma=noise_sigma, rng=rng)
        ds.add(Trajectory(t=t, X=X, state_names=system.state_names,
                          source="universe", metadata={"ic_index": i}))
    return ds
