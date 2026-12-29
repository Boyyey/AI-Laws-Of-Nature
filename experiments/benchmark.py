#!/usr/bin/env python
"""Benchmark: run all built-in universe systems and tabulate recovery metrics."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from core import DiscoveryEngine, ExperimentConfig
from universe.systems import SYSTEMS

CONFIGS = {
    "harmonic_oscillator": dict(noise_sigma=0.005, t_span=(0.0, 20.0), n_points=400),
    "lotka_volterra": dict(noise_sigma=0.01, t_span=(0.0, 20.0), n_points=400),
    "van_der_pol": dict(noise_sigma=0.005, t_span=(0.0, 20.0), n_points=400,
                        library_degree=3),
    # SIR needs more trajectories: S+I+R ~ const makes the state collinear,
    # so identifiability improves with diverse initial conditions.
    "sir_model": dict(noise_sigma=0.005, t_span=(0.0, 60.0), n_points=500,
                      n_trajectories=8),
    "lorenz": dict(noise_sigma=0.0005, t_span=(0.0, 3.0), n_points=600,
                   sindy_alpha=0.01, sindy_threshold=0.2, savgol_window=15),
    "hidden_coupling": dict(noise_sigma=0.005, t_span=(0.0, 20.0), n_points=400),
}


def main() -> int:
    rows = []
    for name, over in CONFIGS.items():
        cfg = ExperimentConfig(system=name, run_gp=False, run_bootstrap=False,
                               gp_generations=0, n_bootstrap=0, **over)
        try:
            rep = DiscoveryEngine(cfg).run().report
            rows.append((name, rep.structural_f1, rep.held_out_r2,
                         rep.held_out_rmse))
            print(f"{name:<22} F1={rep.structural_f1:.3f} "
                  f"R2={rep.held_out_r2:.4f} RMSE={rep.held_out_rmse:.4g}")
        except Exception as e:
            rows.append((name, float("nan"), float("nan"), float("nan")))
            print(f"{name:<22} FAILED: {e}")
    print("\n" + "-" * 60)
    print("Benchmark complete. Reports in experiments/results/<system>/")
    return 0


if __name__ == "__main__":
    sys.exit(main())
