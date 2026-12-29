#!/usr/bin/env python
"""NEUROVERSE CLI.

  python main.py list
  python main.py discover --system lotka_volterra --noise 0.01
  python main.py discover --config experiments/configs/experiment_001.json
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path


def cmd_list(args) -> int:
    from universe.systems import SYSTEMS
    print(f"{'system':<22} {'dim':>3} {'difficulty':>11}  description")
    for name, s in sorted(SYSTEMS.items(), key=lambda kv: kv[1].difficulty):
        print(f"{name:<22} {s.dim:>3} {s.difficulty:>11}  {s.description}")
    return 0


def cmd_discover(args) -> int:
    from core import DiscoveryEngine, ExperimentConfig
    from universe.systems import get_system

    if args.config:
        cfg = ExperimentConfig.from_json(args.config)
    else:
        cfg = ExperimentConfig(
            system=args.system,
            noise_sigma=args.noise,
            n_trajectories=args.trajs,
            n_points=args.points,
            t_span=(0.0, args.t_end),
            library_degree=args.degree,
            run_gp=not args.no_gp,
            run_bootstrap=not args.no_boot,
            gp_generations=args.gp_gens,
            derivative_method=args.derivative,
            seed=args.seed,
        )

    system = get_system(cfg.system)
    print(f"[NEUROVERSE] Discovering laws of '{system.name}' "
          f"(difficulty {system.difficulty})")
    print(f"  observations: {cfg.n_trajectories}+{cfg.n_holdout} trajectories, "
          f"{cfg.n_points} pts, noise sigma={cfg.noise_sigma}")

    engine = DiscoveryEngine(cfg)
    result = engine.run(system.name)

    out_dir = Path(cfg.output_dir) / system.name
    md = result.report.save(out_dir)

    # plots (best-effort)
    try:
        from visualization import plot_discovery, plot_phase_plane
        if result.test_dataset is not None:
            plot_discovery(out_dir, system.name, result.train_dataset,
                           result.test_dataset, result.equations,
                           system.state_names)
            plot_phase_plane(out_dir, system.name,
                             result.train_dataset, system.state_names)
    except Exception as e:
        print(f"  (plotting skipped: {e})")

    rep = result.report
    print("\n=== DISCOVERED ===")
    for sn, eq in zip(rep.state_names, rep.discovered_equations):
        print(f"  d{sn}/dt = {eq}"
              f"   [train R²={result.train_r2[rep.state_names.index(sn)]:.4f}]")
    print("\n=== GROUND TRUTH (hidden during discovery) ===")
    for line in rep.ground_truth_equations:
        print(f"  {line}")
    print(f"\n=== VERITAS ===")
    print(f"  held-out RMSE : {rep.held_out_rmse:.4g}")
    print(f"  held-out R²   : {rep.held_out_r2:.4f}")
    print(f"  structural F1 : {rep.structural_f1:.3f} "
          f"(P={rep.structural_precision:.3f} R={rep.structural_recall:.3f})")
    for n in rep.notes:
        print(f"  note: {n}")
    if result.gp_results:
        print("\n=== EVOLUTIONARY SR ===")
        for sn, g in zip(rep.state_names, result.gp_results):
            print(f"  d{sn}/dt ~ {g.expression_str}  (MSE={g.mse:.3g}, size={g.complexity})")
    print(f"\nReport written to {md}")
    return 0


def main() -> int:
    p = argparse.ArgumentParser(prog="neuroverse",
                                description="Autonomous equation discovery engine")
    sub = p.add_subparsers(dest="cmd", required=True)

    sub.add_parser("list", help="list hidden universe systems")

    d = sub.add_parser("discover", help="run a discovery experiment")
    d.add_argument("--system", default="lotka_volterra")
    d.add_argument("--config", default=None, help="JSON experiment config")
    d.add_argument("--noise", type=float, default=0.01)
    d.add_argument("--trajs", type=int, default=4)
    d.add_argument("--points", type=int, default=400)
    d.add_argument("--t-end", type=float, default=20.0)
    d.add_argument("--degree", type=int, default=2)
    d.add_argument("--derivative", default="savgol",
                   choices=["savgol", "central", "neural"])
    d.add_argument("--gp-gens", type=int, default=30)
    d.add_argument("--no-gp", action="store_true")
    d.add_argument("--no-boot", action="store_true")
    d.add_argument("--seed", type=int, default=0)

    args = p.parse_args()
    if args.cmd == "list":
        return cmd_list(args)
    if args.cmd == "discover":
        return cmd_discover(args)
    return 1


if __name__ == "__main__":
    sys.exit(main())
