"""PDE benchmarks — spatially-extended hidden laws.

Burgers' equation (the classic PDE-FIND benchmark):

    u_t + u u_x = nu u_xx        on x in [0, L), periodic

Simulated by the method of lines: spectral-accurate spatial derivatives,
solve_ivp in time.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.integrate import solve_ivp


@dataclass
class PDESystem:
    name: str
    truth: str
    params: dict


def spectral_derivative(u: np.ndarray, L: float, order: int = 1) -> np.ndarray:
    """d^order/dx^order via FFT on a periodic grid. u: (Nx,) or (Nx, Nt)."""
    Nx = u.shape[0]
    dx = L / Nx
    k = 2 * np.pi * np.fft.fftfreq(Nx, d=dx)
    if u.ndim == 1:
        U = np.fft.fft(u)
        return np.fft.ifft(U * (1j * k) ** order).real
    # axis=0 for (Nx, Nt)
    U = np.fft.fft(u, axis=0)
    return np.fft.ifft(U * ((1j * k) ** order)[:, None], axis=0).real


def burgers_rhs_factory(nu: float, L: float):
    def rhs(t, u_flat, Nx):
        u = u_flat.reshape(Nx)
        ux = spectral_derivative(u, L, 1)
        uxx = spectral_derivative(u, L, 2)
        return (-u * ux + nu * uxx).ravel()
    return rhs


def simulate_burgers(nu: float = 0.01, L: float = 2.0, Nx: int = 256,
                     T: float = 2.0, Nt: int = 100,
                     u0: np.ndarray | None = None,
                     seed: int = 0) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Returns (x, t, U) with U shape (Nx, Nt)."""
    x = np.linspace(0, L, Nx, endpoint=False)
    if u0 is None:
        rng = np.random.default_rng(seed)
        # smooth random initial condition via low Fourier modes
        U0 = np.zeros(Nx, dtype=complex)
        for m in range(1, 4):
            U0[m] = rng.normal() + 1j * rng.normal()
            U0[Nx - m] = np.conj(U0[m])
        u0v = np.fft.ifft(U0).real
        u0v = u0v / np.max(np.abs(u0v)) * 0.8
    else:
        u0v = u0
    t_eval = np.linspace(0, T, Nt)
    sol = solve_ivp(burgers_rhs_factory(nu, L), (0, T), u0v,
                    args=(Nx,), t_eval=t_eval, method="RK45",
                    rtol=1e-7, atol=1e-9)
    if not sol.success:
        raise RuntimeError(f"burgers integration failed: {sol.message}")
    # sol.y is (Nx, Nt): rows = spatial grid points, cols = time samples
    return x, sol.t, sol.y


def fisher_kpp_rhs_factory(D: float, r: float, L: float):
    """Fisher-KPP: u_t = D u_xx + r u (1 - u),  periodic domain."""
    def rhs(t, u_flat, Nx):
        u = u_flat.reshape(Nx)
        uxx = spectral_derivative(u, L, 2)
        return (D * uxx + r * u * (1.0 - u)).ravel()
    return rhs


def simulate_fisher_kpp(D: float = 0.1, r: float = 1.0, L: float = 10.0,
                        Nx: int = 256, T: float = 5.0, Nt: int = 100,
                        u0: np.ndarray | None = None,
                        seed: int = 0) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Returns (x, t, U) with U shape (Nx, Nt)."""
    x = np.linspace(0, L, Nx, endpoint=False)
    if u0 is None:
        rng = np.random.default_rng(seed)
        # localized bump initial condition
        u0v = 0.5 * (1.0 + np.tanh(4.0 * (np.sin(2 * np.pi * x / L)
                                          + 0.3 * rng.normal())))
        u0v = np.clip(u0v, 0.0, 1.0)
    else:
        u0v = u0
    t_eval = np.linspace(0, T, Nt)
    sol = solve_ivp(fisher_kpp_rhs_factory(D, r, L), (0, T), u0v,
                    args=(Nx,), t_eval=t_eval, method="RK45",
                    rtol=1e-7, atol=1e-9)
    if not sol.success:
        raise RuntimeError(f"fisher-kpp integration failed: {sol.message}")
    return x, sol.t, sol.y


BURGERS = PDESystem(
    name="burgers",
    truth=r"u_t = -u*u_x + nu*u_xx",
    params={"nu": 0.01, "L": 2.0},
)

FISHER_KPP = PDESystem(
    name="fisher_kpp",
    truth=r"u_t = D*u_xx + r*u*(1-u)",
    params={"D": 0.1, "r": 1.0, "L": 10.0},
)

PDES: dict[str, PDESystem] = {"burgers": BURGERS, "fisher_kpp": FISHER_KPP}


def simulate_pde(name: str, **kwargs):
    if name == "burgers":
        return simulate_burgers(**kwargs)
    if name == "fisher_kpp":
        return simulate_fisher_kpp(**kwargs)
    raise KeyError(f"unknown PDE '{name}'. Available: {sorted(PDES)}")
