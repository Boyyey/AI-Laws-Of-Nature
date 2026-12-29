import numpy as np

from core import DiscoveryEngine, ExperimentConfig


def test_harmonic_oscillator_recovery():
    """Noise-free harmonic oscillator: SINDy should recover exact terms."""
    cfg = ExperimentConfig(
        system="harmonic_oscillator",
        n_trajectories=3, n_holdout=1, n_points=300,
        t_span=(0.0, 10.0), noise_sigma=0.0,
        derivative_method="central",
        run_gp=False, run_bootstrap=False,
        gp_generations=0, n_bootstrap=0,
    )
    result = DiscoveryEngine(cfg).run()
    rep = result.report
    assert rep.structural_f1 > 0.99, rep.term_details
    # dv/dt should contain only x0 with coefficient ~ -2.0
    v_eq = result.equations[1]
    assert len(v_eq.terms) == 1
    assert v_eq.terms[0].name == "x0"
    assert abs(v_eq.terms[0].coef - (-2.0)) < 0.05
    assert rep.held_out_r2 > 0.99


def test_lotka_volterra_terms():
    """Lotka-Volterra: correct 2-term structure per equation."""
    cfg = ExperimentConfig(
        system="lotka_volterra",
        n_trajectories=4, n_holdout=1, n_points=400,
        t_span=(0.0, 20.0), noise_sigma=0.0,
        derivative_method="savgol",
        run_gp=False, run_bootstrap=False,
        gp_generations=0, n_bootstrap=0,
    )
    result = DiscoveryEngine(cfg).run()
    rep = result.report
    assert rep.structural_f1 >= 0.99, rep.term_details
    prey = result.equations[0]
    names = {t.name for t in prey.terms}
    assert names == {"x0", "x0*x1"}
    coefs = {t.name: t.coef for t in prey.terms}
    assert abs(coefs["x0"] - 1.5) < 0.1
    assert abs(coefs["x0*x1"] - (-0.8)) < 0.1
