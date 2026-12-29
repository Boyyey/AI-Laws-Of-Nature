"""Noise models and resampling for observation robustness studies."""

from __future__ import annotations

import numpy as np

from .dataset import ObservationDataset, Trajectory


def add_gaussian_noise(dataset: ObservationDataset, sigma: float,
                       rng: np.random.Generator | None = None) -> ObservationDataset:
    rng = rng or np.random.default_rng()
    out = ObservationDataset(state_names=dataset.state_names)
    for tr in dataset.trajectories:
        out.add(Trajectory(
            t=tr.t.copy(),
            X=tr.X + rng.normal(0.0, sigma, size=tr.X.shape),
            state_names=tr.state_names, source=tr.source,
            metadata=dict(tr.metadata),
        ))
    return out


def subsample(traj: Trajectory, stride: int) -> Trajectory:
    """Coarser sampling frequency — a VERITAS robustness probe."""
    return Trajectory(t=traj.t[::stride], X=traj.X[::stride],
                      state_names=traj.state_names, source=traj.source,
                      metadata={**traj.metadata, "stride": stride})
