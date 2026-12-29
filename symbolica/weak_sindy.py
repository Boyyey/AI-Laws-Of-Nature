"""Weak-form PDE discovery (PDE-FIND style).

Instead of estimating noisy pointwise derivatives, test the PDE against
compactly-supported test functions phi_m(x, t):

    u_t = sum_j c_j f_j(u, u_x, ...)

Multiplying by phi and integrating by parts in time:

    -∫∫ u phi_t  =  sum_j c_j ∫∫ phi f_j

All spatial derivatives inside f_j are computed accurately (spectral for
periodic grids). The time derivative NEVER appears — it moved onto phi.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from universe.pdes import spectral_derivative


def _bump_1d(coords: np.ndarray, center: float, width: float):
    """cos^2 bump with compact support on [center-w/2, center+w/2].

    Returns (phi, dphi/dcoord)."""
    z = (coords - center) / (width / 2.0)
    inside = np.abs(z) <= 1.0
    phi = np.where(inside, np.cos(0.5 * np.pi * z) ** 2, 0.0)
    # d/dx cos^2(pi z /2) = -(pi/w) sin(pi z) ... derive:
    # phi = cos^2(a z), a=pi/2; dphi/dx = 2 cos(a z)(-sin(a z)) a dz/dx
    #      = -a sin(2 a z) * (2/width) = -(pi/width) sin(pi z)
    dphi = np.where(inside, -(np.pi / width) * np.sin(np.pi * z), 0.0)
    return phi, dphi


def build_test_functions(x: np.ndarray, t: np.ndarray,
                         nx_bumps: int = 6, nt_bumps: int = 6):
    """Separable cos^2 bumps tiling the interior of the (x, t) domain."""
    L = x[-1] - x[0] + (x[1] - x[0])
    T = t[-1] - t[0] + (t[1] - t[0])
    wx = L / nx_bumps
    wt = T / nt_bumps
    xc = np.linspace(x[0] + wx / 2, x[-1] + (x[1]-x[0]) - wx / 2, nx_bumps)
    tc = np.linspace(t[0] + wt / 2, t[-1] + (t[1]-t[0]) - wt / 2, nt_bumps)

    bx, dbx = [], []
    for c in xc:
        p, dp = _bump_1d(x, c, wx * 0.95)
        bx.append(p); dbx.append(dp)
    bt, dbt = [], []
    for c in tc:
        p, dp = _bump_1d(t, c, wt * 0.95)
        bt.append(p); dbt.append(dp)
    return bx, bt, dbt, wx, wt


def candidate_fields(U: np.ndarray, x: np.ndarray, dx: float,
                     names: list[str] | None = None) -> tuple[np.ndarray, list[str]]:
    """Build candidate RHS fields f_j(u, derivatives) on the (Nx, Nt) grid.

    Returns fields of shape (n_terms, Nx*Nt) and term names.
    """
    L = (x[-1] - x[0]) + dx
    u = U
    ux = spectral_derivative(u, L, 1)
    uxx = spectral_derivative(u, L, 2)

    fields = {
        "u*u_x": u * ux,
        "u_xx": uxx,
        "u_x": ux,
        "u": u,
        "u^2": u ** 2,
        "u^3": u ** 3,
        "1": np.ones_like(u),
    }
    if names is not None:
        fields = {k: v for k, v in fields.items() if k in names}
    keys = list(fields)
    F = np.stack([fields[k].ravel() for k in keys])
    return F, keys


@dataclass
class PDDiscovery:
    terms: list[tuple[str, float]]
    expression: str
    residual: float
    n_tests: int

    def __repr__(self):
        return f"u_t = {self.expression}"


def weak_sindy(x: np.ndarray, t: np.ndarray, U: np.ndarray,
               candidate_names: list[str] | None = None,
               nx_bumps: int = 6, nt_bumps: int = 6,
               threshold: float = 0.05, alpha: float = 1e-6,
               max_iter: int = 15) -> PDDiscovery:
    dx = float(x[1] - x[0])
    dt = float(t[1] - t[0])
    dA = dx * dt

    bx, bt, dbt, _, _ = build_test_functions(x, t, nx_bumps, nt_bumps)
    F, keys = candidate_fields(U, x, dx, candidate_names)
    Uflat = U.ravel()

    # Assemble weak system:  A c = B
    # A[m,j] = sum phi_m * f_j * dA ;  B[m] = -sum u * phi_t * dA
    M = len(bx) * len(bt)
    A = np.zeros((M, F.shape[0]))
    B = np.zeros(M)
    row = 0
    for ip, bxv in enumerate(bx):
        for jt, btv in enumerate(bt):
            phi = np.outer(bxv, btv).ravel()          # (Nx*Nt,)
            phi_t = np.outer(bxv, dbt[jt]).ravel()    # d phi / dt (x-part const in t)
            A[row] = (phi[None, :] * F).sum(axis=1) * dA
            B[row] = -float((Uflat * phi_t).sum()) * dA
            row += 1

    # normalize columns, STLSQ-style thresholding relative to ||B||
    scale = np.linalg.norm(A, axis=0)
    scale[scale == 0] = 1.0
    An = A / scale
    Bn = np.linalg.norm(B)
    if Bn == 0:
        Bn = 1.0

    Ai = An.T @ An + alpha * np.eye(An.shape[1])
    c = np.linalg.solve(Ai, An.T @ B)
    target = threshold * Bn
    for _ in range(max_iter):
        c_new = c.copy()
        c_new[np.abs(c_new) < target] = 0.0
        sup = np.flatnonzero(np.abs(c_new) > 0)
        if len(sup) == 0:
            break
        coef, *_ = np.linalg.lstsq(An[:, sup], B, rcond=None)
        c_new[:] = 0.0
        c_new[sup] = coef
        if np.allclose(c_new, c, atol=1e-12):
            c = c_new
            break
        c = c_new

    # back to raw coefficient units: A_raw @ c_raw = B  with A_raw = An*scale
    # prediction uses An @ c_norm ; raw field coefficients c_raw = c_norm / scale
    c_raw = c / scale

    terms = [(keys[j], float(c_raw[j])) for j in range(len(keys))
             if abs(c_raw[j]) > 1e-9]
    resid = A @ c_raw - B
    rel_res = float(np.linalg.norm(resid) / max(np.linalg.norm(B), 1e-12))

    expr = " + ".join(
        f"({coef:.5g})*{name}" for name, coef in terms) or "0"
    return PDDiscovery(terms=terms, expression=expr, residual=rel_res,
                       n_tests=M)


def burgers_law_string(discovery: PDDiscovery, nu_hint: float | None = None) -> str:
    return f"u_t = {discovery.expression}"
