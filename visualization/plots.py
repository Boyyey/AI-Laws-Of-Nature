"""VISUALIZATION — scientific plots for trajectories and discoveries."""

from __future__ import annotations

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from observatory.dataset import ObservationDataset
from symbolica.sindy import DiscoveredEquation
from veritas.validation import integrate_discovered


def plot_discovery(result_out: Path, system_name: str,
                   train: ObservationDataset, test: ObservationDataset,
                   equations: list[DiscoveredEquation],
                   state_names: list[str]) -> Path:
    """Side-by-side: observed vs discovered-model trajectories."""
    n_traj = min(2, len(test.trajectories))
    d = len(state_names)
    fig, axes = plt.subplots(n_traj, d, figsize=(4 * d, 3 * n_traj),
                             squeeze=False)
    for i, tr in enumerate(test.trajectories[:n_traj]):
        try:
            _, X_pred = integrate_discovered(
                equations, tr.X[0], (tr.t[0], tr.t[-1]), tr.n_points,
                t_eval=tr.t)
        except Exception:
            X_pred = np.full_like(tr.X, np.nan)
        for j, name in enumerate(state_names):
            ax = axes[i][j]
            ax.plot(tr.t, tr.X[:, j], "k-", lw=1.2, label="observed")
            ax.plot(tr.t, X_pred[:, j], "r--", lw=1.2, label="discovered")
            ax.set_title(f"traj {i} — {name}")
            ax.set_xlabel("t")
            if i == 0:
                ax.legend(fontsize=7)
    fig.suptitle(f"NEUROVERSE — {system_name}: held-out prediction")
    fig.tight_layout()
    path = result_out / "trajectories.png"
    fig.savefig(path, dpi=130)
    plt.close(fig)
    return path


def plot_phase_plane(result_out: Path, system_name: str,
                     dataset: ObservationDataset, state_names: list[str],
                     equations: list[DiscoveredEquation] | None = None) -> Path:
    """Phase portrait for 2-D systems (first two states)."""
    if len(state_names) < 2 or not dataset.trajectories:
        return result_out / "phase.png"
    fig, ax = plt.subplots(figsize=(6, 5))
    for tr in dataset.trajectories:
        ax.plot(tr.X[:, 0], tr.X[:, 1], lw=1, alpha=0.7)
    ax.set_xlabel(state_names[0])
    ax.set_ylabel(state_names[1])
    ax.set_title(f"{system_name} — phase plane ({state_names[0]} vs {state_names[1]})")
    fig.tight_layout()
    path = result_out / "phase.png"
    fig.savefig(path, dpi=130)
    plt.close(fig)
    return path
