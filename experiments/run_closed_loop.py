#!/usr/bin/env python
"""Run a closed-loop autonomous discovery experiment."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np

from core import ExperimentConfig
from experiment.closed_loop import run_closed_loop
from universe.systems import get_system


def main() -> int:
    import argparse
    p = argparse.ArgumentParser(description="Closed-loop discovery experiment")
    p.add_argument("--system", default="lotka_volterra")
    p.add_argument("--cycles", type=int, default=2)
    p.add_argument("--noise", type=float, default=0.01)
    p.add_argument("--trajs", type=int, default=3)
    p.add_argument("--points", type=int, default=300)
    p.add_argument("--t-end", type=float, default=15.0)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--no-gp", action="store_true")
    args = p.parse_args()

    cfg = ExperimentConfig(
        system=args.system, noise_sigma=args.noise,
        n_trajectories=args.trajs, n_points=args.points,
        t_span=(0.0, args.t_end), run_gp=False, run_bootstrap=False,
        gp_generations=0, n_bootstrap=0, run_experiment_design=False,
        seed=args.seed)
    system = get_system(args.system)

    print(f"[CLOSED-LOOP] {system.name}: {args.cycles} experiment cycles "
          f"({args.trajs} initial trajectories + noise sigma={args.noise})")
    res = run_closed_loop(system, cfg, n_cycles=args.cycles, seed=args.seed)

    for c in res.cycles:
        print(f"\n--- cycle {c.cycle} ---")
        print(f"  structural F1 : {c.structural_f1:.3f}")
        print(f"  held-out R²   : {c.held_out_r2:.4f}")
        for sn, eq in zip(system.state_names, c.discovered):
            print(f"  d{sn}/dt = {eq}")
        if c.proposal:
            print(f"  EXPERIMENT   : {c.proposal[:110]}")

    print("\n=== GROUND TRUTH ===")
    for line in system.truth_equations():
        print(f"  {line}")
    imp = res.improvement
    print(f"\nF1 delta: {imp['structural_f1_delta']:+.3f}   "
          f"R² delta: {imp['held_out_r2_delta']:+.4f}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
