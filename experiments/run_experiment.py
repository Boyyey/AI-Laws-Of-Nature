#!/usr/bin/env python
"""Run a NEUROVERSE experiment from a JSON config."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from core import DiscoveryEngine, ExperimentConfig
from visualization import plot_discovery, plot_phase_plane


def main() -> int:
    if len(sys.argv) < 2:
        print("usage: python experiments/run_experiment.py <config.json>")
        return 2
    cfg = ExperimentConfig.from_json(sys.argv[1])
    engine = DiscoveryEngine(cfg)
    result = engine.run(cfg.system)

    out_dir = Path(cfg.output_dir) / result.system_name
    md = result.report.save(out_dir)
    if result.test_dataset is not None:
        plot_discovery(out_dir, result.system_name, result.train_dataset,
                       result.test_dataset, result.equations, result.report.state_names)
        plot_phase_plane(out_dir, result.system_name, result.train_dataset,
                         result.report.state_names)

    rep = result.report
    print(rep.to_markdown())
    print(f"\nSaved -> {md}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
