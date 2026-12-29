"""NEUROVERSE UNIVERSE — hidden-law dynamical systems.

Each system knows its true governing equations. The discovery engine only
ever receives trajectories. Ground truth is kept here and used solely by
VERITAS for scoring — never fed into discovery.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable

import numpy as np
from scipy.integrate import solve_ivp


@dataclass
class DynamicsSystem:
    """A hidden dynamical system:  dx/dt = f(x, params)."""

    name: str
    state_names: list[str]
    rhs: Callable[[float, np.ndarray, np.ndarray], np.ndarray]
    default_params: np.ndarray
    truth_fn: Callable[[np.ndarray], list[str]]
    param_names: list[str] = field(default_factory=list)
    difficulty: int = 1
    description: str = ""
    # (lower, upper) bounds used to sample random initial conditions
    ic_bounds: tuple[float, float] = (0.5, 1.5)
    # canonical library term names per state, e.g. ["x0", "x0*x1"] — used ONLY
    # by VERITAS to score structural recovery. Never shown to discovery.
    expected_terms: list[list[str]] | None = None

    @property
    def dim(self) -> int:
        return len(self.state_names)

    def rhs_t(self, t: float, x: np.ndarray, params: np.ndarray) -> np.ndarray:
        return np.asarray(self.rhs(t, x, params), dtype=float)

    def sample_ic(self, rng: np.random.Generator) -> np.ndarray:
        lo, hi = self.ic_bounds
        return rng.uniform(lo, hi, size=self.dim)

    def truth_equations(self, params: np.ndarray | None = None) -> list[str]:
        """Human-readable ground truth (for VERITAS reports only)."""
        p = self.default_params if params is None else params
        return self.truth_fn(p)


def simulate(
    system: DynamicsSystem,
    x0: np.ndarray,
    t_span: tuple[float, float],
    n_points: int,
    params: np.ndarray | None = None,
    noise_sigma: float = 0.0,
    rng: np.random.Generator | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Integrate the hidden system and optionally corrupt observations."""
    p = system.default_params if params is None else params
    t_eval = np.linspace(t_span[0], t_span[1], n_points)
    sol = solve_ivp(
        lambda t, x: system.rhs_t(t, x, p),
        t_span,
        x0,
        t_eval=t_eval,
        method="LSODA",
        rtol=1e-9,
        atol=1e-11,
    )
    if not sol.success:
        raise RuntimeError(f"integration failed for {system.name}: {sol.message}")
    X = sol.y.T
    if noise_sigma > 0:
        if rng is None:
            rng = np.random.default_rng()
        X = X + rng.normal(0.0, noise_sigma, size=X.shape)
    return sol.t, X


# ---------------------------------------------------------------------------
# Level 1 — Harmonic oscillator:  x'' = -k x   (state: [x, v])
# ---------------------------------------------------------------------------

def _harmonic_rhs(t, x, p):
    return np.array([x[1], -p[0] * x[0]])


def _harmonic_truth(p):
    return [r"dx/dt = v", rf"dv/dt = -{p[0]:.4g}*x"]


HARMONIC_OSCILLATOR = DynamicsSystem(
    name="harmonic_oscillator",
    state_names=["x", "v"],
    rhs=_harmonic_rhs,
    default_params=np.array([2.0]),
    truth_fn=_harmonic_truth,
    param_names=["k"],
    difficulty=1,
    description=r"$\ddot{x} = -k x$  —  second-order linear oscillator",
    ic_bounds=(0.5, 1.5),
    expected_terms=[["x1"], ["x0"]],
)


# ---------------------------------------------------------------------------
# Level 2 — Lotka-Volterra predator-prey
#   dx/dt = a x - b x y
#   dy/dt = c x y - d y
# ---------------------------------------------------------------------------

def _lotka_volterra_rhs(t, x, p):
    a, b, c, d = p
    prey, pred = np.maximum(x[0], 0.0), np.maximum(x[1], 0.0)
    return np.array([a * prey - b * prey * pred, c * prey * pred - d * pred])


def _lv_truth(p):
    a, b, c, d = p
    return [
        rf"dx/dt = {a:.4g}*x - {b:.4g}*x*y",
        rf"dy/dt = {c:.4g}*x*y - {d:.4g}*y",
    ]


LOTKA_VOLTERRA = DynamicsSystem(
    name="lotka_volterra",
    state_names=["prey", "predator"],
    rhs=_lotka_volterra_rhs,
    default_params=np.array([1.5, 0.8, 0.6, 1.2]),
    truth_fn=_lv_truth,
    param_names=["a", "b", "c", "d"],
    difficulty=2,
    description="Lotka-Volterra predator-prey (Experiment 001)",
    expected_terms=[["x0", "x0*x1"], ["x0*x1", "x1"]],
)


# ---------------------------------------------------------------------------
# Level 4 — Lorenz attractor
#   dx/dt = sigma (y - x)
#   dy/dt = x (rho - z) - y
#   dz/dt = x y - beta z
# ---------------------------------------------------------------------------

def _lorenz_rhs(t, x, p):
    sigma, rho, beta = p
    return np.array([
        sigma * (x[1] - x[0]),
        x[0] * (rho - x[2]) - x[1],
        x[0] * x[1] - beta * x[2],
    ])


def _lorenz_truth(p):
    s, r, b = p
    return [
        rf"dx/dt = {s:.4g}*(y - x)",
        rf"dy/dt = x*({r:.4g} - z) - y",
        rf"dz/dt = x*y - {b:.4g}*z",
    ]


LORENZ = DynamicsSystem(
    name="lorenz",
    state_names=["x", "y", "z"],
    rhs=_lorenz_rhs,
    default_params=np.array([10.0, 28.0, 8.0 / 3.0]),
    truth_fn=_lorenz_truth,
    param_names=["sigma", "rho", "beta"],
    difficulty=4,
    description=r"Lorenz-63 chaotic attractor",
    ic_bounds=(0.1, 1.0),
    expected_terms=[
        ["x0", "x1"],
        ["x0", "x1", "x0*x2"],
        ["x0*x1", "x2"],
    ],
)


# ---------------------------------------------------------------------------
# Hidden-interaction benchmark — a secret coupling the engine must find:
#   dx/dt = a x - b x y + g z^2
#   dy/dt = c x y - d y
#   dz/dt = p x - q z
# ---------------------------------------------------------------------------

def _hidden_rhs(t, x, p):
    a, b, c, d, g, px, q = p
    X, Y, Z = np.maximum(x, 0.0)
    return np.array([
        a * X - b * X * Y + g * Z * Z,
        c * X * Y - d * Y,
        px * X - q * Z,
    ])


def _hidden_truth(p):
    a, b, c, d, g, px, q = p
    return [
        rf"dx/dt = {a:.4g}*x - {b:.4g}*x*y + {g:.4g}*z^2",
        rf"dy/dt = {c:.4g}*x*y - {d:.4g}*y",
        rf"dz/dt = {px:.4g}*x - {q:.4g}*z",
    ]


HIDDEN_COUPLING = DynamicsSystem(
    name="hidden_coupling",
    state_names=["x", "y", "z"],
    rhs=_hidden_rhs,
    default_params=np.array([1.0, 0.5, 0.4, 0.8, 0.3, 0.2, 0.5]),
    truth_fn=_hidden_truth,
    param_names=["a", "b", "c", "d", "gamma", "p", "q"],
    difficulty=6,
    description="Secret z^2 -> x coupling; hardest built-in benchmark",
    ic_bounds=(0.5, 1.2),
    expected_terms=[
        ["x0", "x0*x1", "x2*x2"],
        ["x0*x1", "x1"],
        ["x0", "x2"],
    ],
)


# ---------------------------------------------------------------------------
# Level 3 — Van der Pol oscillator (nonlinear damping)
#   dx/dt = v
#   dv/dt = mu (1 - x^2) v - x  = mu v - mu x^2 v - x
# Requires library_degree >= 3 (term x^2 * v).
# ---------------------------------------------------------------------------

def _vdp_rhs(t, x, p):
    mu = p[0]
    return np.array([x[1], mu * (1.0 - x[0] ** 2) * x[1] - x[0]])


def _vdp_truth(p):
    return [r"dx/dt = v",
            rf"dv/dt = {p[0]:.4g}*v - {p[0]:.4g}*x^2*v - x"]


VAN_DER_POL = DynamicsSystem(
    name="van_der_pol",
    state_names=["x", "v"],
    rhs=_vdp_rhs,
    default_params=np.array([1.5]),
    truth_fn=_vdp_truth,
    param_names=["mu"],
    difficulty=3,
    description="Van der Pol relaxation oscillator (needs degree-3 library)",
    ic_bounds=(0.5, 1.5),
    expected_terms=[["x1"], ["x1", "x0", "x0*x0*x1"]],
)


# ---------------------------------------------------------------------------
# Level 3 — SIR epidemic model
#   dS/dt = -beta S I
#   dI/dt =  beta S I - gamma I
#   dR/dt =  gamma I
# ---------------------------------------------------------------------------

def _sir_rhs(t, x, p):
    beta, gamma = p
    S, I, R = np.maximum(x, 0.0)
    return np.array([-beta * S * I, beta * S * I - gamma * I, gamma * I])


def _sir_truth(p):
    b, g = p
    return [rf"dS/dt = -{b:.4g}*S*I",
            rf"dI/dt = {b:.4g}*S*I - {g:.4g}*I",
            rf"dR/dt = {g:.4g}*I"]


SIR_MODEL = DynamicsSystem(
    name="sir_model",
    state_names=["S", "I", "R"],
    rhs=_sir_rhs,
    default_params=np.array([0.4, 0.1]),
    truth_fn=_sir_truth,
    param_names=["beta", "gamma"],
    difficulty=3,
    description="SIR compartmental epidemic model",
    ic_bounds=(0.5, 1.0),
    expected_terms=[["x0*x1"], ["x0*x1", "x1"], ["x1"]],
)


SYSTEMS: dict[str, DynamicsSystem] = {
    s.name: s for s in [HARMONIC_OSCILLATOR, LOTKA_VOLTERRA, VAN_DER_POL,
                       SIR_MODEL, LORENZ, HIDDEN_COUPLING]
}


def get_system(name: str) -> DynamicsSystem:
    if name not in SYSTEMS:
        raise KeyError(f"unknown system '{name}'. Available: {sorted(SYSTEMS)}")
    return SYSTEMS[name]
