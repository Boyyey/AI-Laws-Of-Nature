import numpy as np

from core import ExperimentConfig
from experiment.closed_loop import run_closed_loop
from universe.systems import get_system


def test_closed_loop_runs_and_improves_or_holds():
    """One experiment cycle should run end-to-end and not degrade discovery."""
    system = get_system("harmonic_oscillator")
    cfg = ExperimentConfig(
        system="harmonic_oscillator", n_trajectories=3, n_holdout=1,
        n_points=200, t_span=(0.0, 10.0), noise_sigma=0.01,
        run_gp=False, run_bootstrap=False, gp_generations=0, n_bootstrap=0,
        run_experiment_design=False)
    res = run_closed_loop(system, cfg, n_cycles=1, seed=0)
    assert len(res.cycles) == 2
    # harmonic oscillator is exactly recoverable; adding data must not hurt
    assert res.cycles[-1].structural_f1 >= res.cycles[0].structural_f1 - 1e-9
    assert res.cycles[-1].held_out_r2 > 0.9
