import numpy as np

from perception.trajectory_net import TrajectoryNet, neural_derivatives
from universe.systems import HARMONIC_OSCILLATOR, simulate


def test_neural_derivative_accuracy():
    """Autodiff derivatives of the fitted trajectory net should match
    finite differences of the clean signal."""
    t, X = simulate(HARMONIC_OSCILLATOR, np.array([1.2, 0.3]),
                    (0.0, 10.0), 200, noise_sigma=0.0)
    net = TrajectoryNet(t, X, hidden=48, depth=3, epochs=800, lr=3e-3)
    dX = net.derivative(t)
    _, Xc = simulate(HARMONIC_OSCILLATOR, np.array([1.2, 0.3]),
                     (0.0, 10.0), 200)
    dt = np.gradient(Xc, t, axis=0, edge_order=2)
    rmse = float(np.sqrt(np.mean((dX - dt) ** 2)))
    assert rmse < 0.3


def test_predict_roundtrip():
    t, X = simulate(HARMONIC_OSCILLATOR, np.array([1.0, 0.5]),
                    (0.0, 5.0), 100, noise_sigma=0.0)
    net = TrajectoryNet(t, X, hidden=48, depth=2, epochs=500, lr=3e-3)
    Xp = net.predict(t)
    assert np.sqrt(np.mean((Xp - X) ** 2)) < 0.05
