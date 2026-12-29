import numpy as np

from constraints.units import Unit, METER, SECOND, KILOGRAM, NEWTON, check_additive_consistency
from constraints.conservation import energy_drift_harmonic, boundedness_check
from symbolica.eval_terms import eval_term
from evolution.gp import Node, SymbolicRegressionGP


def test_unit_algebra():
    assert NEWTON == KILOGRAM * METER / (SECOND ** 2)
    ok, problems = check_additive_consistency(
        [("force", NEWTON), ("ma", NEWTON)], NEWTON)
    assert ok and not problems
    ok, problems = check_additive_consistency(
        [("force", NEWTON), ("bad", METER)], NEWTON)
    assert not ok and problems


def test_energy_conservation():
    t = np.linspace(0, 10, 400)
    w = np.sqrt(2.0)
    X = np.column_stack([np.cos(w * t), -w * np.sin(w * t)])
    drift = energy_drift_harmonic(t, X, k=2.0)
    assert drift < 1e-6


def test_eval_term():
    X = np.array([[1.0, 2.0], [3.0, 4.0]])
    assert np.allclose(eval_term("1", X), 1.0)
    assert np.allclose(eval_term("x0*x1", X), [2.0, 12.0])
    assert np.allclose(eval_term("sin(x1)", X), np.sin([2.0, 4.0]))


def test_gp_finds_linear():
    """GP should rediscover y = 2*x0 - 0.5*x1 quickly."""
    rng = np.random.default_rng(0)
    X = rng.uniform(-1, 1, size=(200, 2))
    y = 2 * X[:, 0] - 0.5 * X[:, 1]
    gp = SymbolicRegressionGP(population_size=150, generations=60,
                              complexity_penalty=1e-5, seed=0)
    res = gp.evolve(X, y, dim=2)
    assert res.mse < 1e-4
