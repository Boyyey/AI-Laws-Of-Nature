"""Experiment configuration."""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from pathlib import Path


@dataclass
class ExperimentConfig:
    system: str = "lotka_volterra"
    # observation design
    n_trajectories: int = 4
    n_holdout: int = 1
    t_span: tuple[float, float] = (0.0, 20.0)
    n_points: int = 400
    noise_sigma: float = 0.01
    seed: int = 0
    # perception
    derivative_method: str = "savgol"      # 'savgol' | 'central' | 'neural'
    savgol_window: int = 11
    savgol_polyorder: int = 3
    nn_hidden: int = 64
    nn_epochs: int = 2000
    # symbolica (SINDy)
    library_degree: int = 2
    include_trig: bool = False
    include_exp: bool = False
    sindy_alpha: float = 0.05
    sindy_threshold: float = 0.1
    # evolution (GP symbolic regression); set generations=0 to disable
    gp_population: int = 120
    gp_generations: int = 30
    gp_complexity_penalty: float = 1e-4
    # uncertainty
    n_bootstrap: int = 10
    # experiment (active learning)
    run_experiment_design: bool = True
    experiment_candidates: int = 100
    # output
    output_dir: str = "experiments/results"
    run_gp: bool = True
    run_bootstrap: bool = True

    def to_dict(self) -> dict:
        d = asdict(self)
        d["t_span"] = list(self.t_span)
        return d

    @classmethod
    def from_json(cls, path: str | Path) -> "ExperimentConfig":
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        if "t_span" in data:
            data["t_span"] = tuple(data["t_span"])
        return cls(**{k: v for k, v in data.items() if k in cls.__dataclass_fields__})
