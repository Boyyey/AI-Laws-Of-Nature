"""OBSERVATORY — universal observation representation.

Ground-truth equations are NEVER stored here. The discovery engine sees only
(t, x) samples plus optional measurement metadata.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np


@dataclass
class Trajectory:
    """One observed trajectory: times t (n,) and states X (n, d)."""

    t: np.ndarray
    X: np.ndarray
    state_names: list[str] = field(default_factory=list)
    source: str = "simulation"
    metadata: dict = field(default_factory=dict)

    def __post_init__(self) -> None:
        self.t = np.asarray(self.t, dtype=float)
        self.X = np.asarray(self.X, dtype=float)
        if self.X.ndim == 1:
            self.X = self.X[:, None]
        if self.X.shape[0] != self.t.shape[0]:
            raise ValueError("t and X have mismatched lengths")

    @property
    def n_points(self) -> int:
        return len(self.t)

    @property
    def dim(self) -> int:
        return self.X.shape[1]

    def slice(self, start: int, stop: int) -> "Trajectory":
        return Trajectory(
            t=self.t[start:stop],
            X=self.X[start:stop],
            state_names=self.state_names,
            source=self.source,
            metadata=dict(self.metadata),
        )


@dataclass
class ObservationDataset:
    """A collection of trajectories = the full observation set D."""

    trajectories: list[Trajectory] = field(default_factory=list)
    state_names: list[str] = field(default_factory=list)

    def add(self, traj: Trajectory) -> None:
        if not self.state_names:
            self.state_names = list(traj.state_names)
        self.trajectories.append(traj)

    @property
    def n_trajectories(self) -> int:
        return len(self.trajectories)

    @property
    def dim(self) -> int:
        return self.trajectories[0].dim if self.trajectories else 0

    def merged(self) -> tuple[np.ndarray, np.ndarray]:
        """Concatenate all trajectories -> (times, states) row blocks."""
        ts, xs = [], []
        for tr in self.trajectories:
            ts.append(tr.t)
            xs.append(tr.X)
        return np.concatenate(ts), np.vstack(xs)

    def hold_out(self, n_holdout: int = 1) -> tuple["ObservationDataset", "ObservationDataset"]:
        """Split by WHOLE trajectories (never adjacent time points)."""
        if n_holdout >= len(self.trajectories):
            raise ValueError("need at least n_holdout+1 trajectories to split")
        rng = np.random.default_rng(0)
        idx = rng.permutation(len(self.trajectories))
        hold_idx = set(idx[:n_holdout].tolist())
        train = ObservationDataset(state_names=self.state_names)
        test = ObservationDataset(state_names=self.state_names)
        for i, tr in enumerate(self.trajectories):
            (test if i in hold_idx else train).add(tr)
        return train, test
