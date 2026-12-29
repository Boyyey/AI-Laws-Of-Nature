"""SINDy — Sparse Identification of Nonlinear Dynamics.

Solves   min_Xi  || dX - Theta(X) Xi ||^2  s.t.  Xi is row-sparse,
via Sequentially Thresholded Least Squares (STLSQ): iterate
least-squares -> hard-threshold small coefficients -> refit.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from .library import Library, build_library


@dataclass
class DiscoveredTerm:
    name: str
    coef: float

    def __repr__(self) -> str:
        sign = "+" if self.coef >= 0 else "-"
        return f"{sign}{abs(self.coef):.4g}*{self.name}"


@dataclass
class DiscoveredEquation:
    """One discovered ODE right-hand side for a single state variable."""

    state_name: str
    terms: list[DiscoveredTerm]
    r_squared: float
    library_names: list[str] = field(default_factory=list)
    coef_vector: np.ndarray | None = None

    @property
    def n_terms(self) -> int:
        return len(self.terms)

    def expression_str(self) -> str:
        if not self.terms:
            return "0"
        out = ""
        for t in self.terms:
            if t.name == "1":
                piece = f"{t.coef:.6g}"
            else:
                piece = f"{abs(t.coef):.6g}*{t.name}"
            if not out:
                out = ("-" if t.coef < 0 else "") + piece
            else:
                out += f" {'-' if t.coef < 0 else '+'} {piece}"
        return out

    def sympy_expr(self):
        import sympy as sp

        x_syms = sp.symbols(" ".join(self.library_names_to_vars()))
        expr = sp.Integer(0)
        var_map = dict(zip(self.library_names_to_vars(), x_syms))
        # rebuild each term from its name
        for t in self.terms:
            expr += t.coef * _term_to_sympy(t.name, var_map)
        return sp.simplify(expr)

    def library_names_to_vars(self) -> list[str]:
        # variable names used inside term labels like x0*x1, sin(x2)
        import re
        vars_ = set()
        for t in self.terms:
            vars_.update(re.findall(r"x\d+", t.name))
        return sorted(vars_, key=lambda s: int(s[1:]))


def _term_to_sympy(name: str, var_map: dict):
    import sympy as sp
    import re

    if name == "1":
        return sp.Integer(1)
    expr = sp.Integer(1)
    # split on '*' but keep function calls intact
    for part in re.split(r"\*(?![^(]*\))", name):
        part = part.strip()
        m = re.fullmatch(r"(sin|cos|exp)\((x\d+)\)", part)
        if m:
            fn, var = m.group(1), var_map[m.group(2)]
            expr *= getattr(sp, fn)(var)
        elif re.fullmatch(r"x\d+", part):
            expr *= var_map[part]
        else:
            raise ValueError(f"unparseable term '{part}' in '{name}'")
    return expr


def stlsq(Theta: np.ndarray, dX: np.ndarray, alpha: float = 0.05,
          threshold: float = 0.1, max_iter: int = 20) -> np.ndarray:
    """Sequentially thresholded least squares for multiple RHS at once.

    Theta: (n, p) candidate library with UNIT-NORM columns;
    dX: (n, d) derivatives.

    A coefficient Xi[k, j] is dropped when its term's contribution norm
    |Xi[k,j]| * ||Theta[:,k]|| (= |Xi[k,j]| since columns are normalized)
    falls below ``threshold`` times ||dX[:,j]|| — i.e. the term explains
    less than ``threshold`` of the target's energy.

    Returns Xi: (p, d) coefficient matrix in the NORMALIZED basis
    (caller converts to raw units via library scales).
    """
    n, p = Theta.shape
    d = dX.shape[1]
    target_norm = np.linalg.norm(dX, axis=0)          # (d,)
    target_norm[target_norm == 0] = 1.0

    A = Theta.T @ Theta + alpha * np.eye(p)
    Xi = np.linalg.solve(A, Theta.T @ dX)

    for _ in range(max_iter):
        Xi_new = Xi.copy()
        # hard-threshold: drop terms contributing < threshold * ||dX_j||
        for j in range(d):
            cutoff = threshold * target_norm[j]
            Xi_new[np.abs(Xi_new[:, j]) < cutoff, j] = 0.0
        # refit each output on its surviving support
        for j in range(d):
            support = np.flatnonzero(Xi_new[:, j] != 0)
            if len(support) == 0:
                Xi_new[:, j] = 0.0
                continue
            coef, *_ = np.linalg.lstsq(Theta[:, support], dX[:, j], rcond=None)
            Xi_new[:, j] = 0.0
            Xi_new[support, j] = coef
        if np.allclose(Xi_new, Xi, atol=1e-12):
            Xi = Xi_new
            break
        Xi = Xi_new
    return Xi


class SINDyDiscovery:
    """Discover governing equations via sparse regression on a library."""

    def __init__(self, degree: int = 2, alpha: float = 0.05,
                 threshold: float = 0.1, include_trig: bool = False,
                 include_exp: bool = False):
        self.degree = degree
        self.alpha = alpha
        self.threshold = threshold
        self.include_trig = include_trig
        self.include_exp = include_exp

    def fit(self, X: np.ndarray, dX: np.ndarray,
            state_names: list[str]) -> tuple[list[DiscoveredEquation], Library]:
        X = np.asarray(X, dtype=float)
        dX = np.asarray(dX, dtype=float)
        lib = build_library(X, state_names, degree=self.degree,
                            include_trig=self.include_trig,
                            include_exp=self.include_exp)
        Xi_norm = stlsq(lib.Theta, dX, alpha=self.alpha,
                        threshold=self.threshold)
        # Theta_norm = Theta_raw / scale  =>  c_norm = c_raw * scale
        # therefore c_raw = c_norm / scale
        Xi_raw = Xi_norm / lib.scales[:, None]

        equations = []
        for j, sname in enumerate(state_names):
            terms = []
            for k in range(lib.n_terms):
                c = Xi_raw[k, j]
                if abs(c) > 1e-8:
                    terms.append(DiscoveredTerm(lib.names[k], float(c)))
            pred = lib.Theta @ Xi_norm[:, j]
            ss_res = float(np.sum((dX[:, j] - pred) ** 2))
            ss_tot = float(np.sum((dX[:, j] - dX[:, j].mean()) ** 2))
            r2 = 1.0 - ss_res / ss_tot if ss_tot > 0 else 0.0
            equations.append(DiscoveredEquation(
                state_name=sname,
                terms=terms,
                r_squared=r2,
                library_names=lib.names,
                coef_vector=Xi_raw[:, j].copy(),
            ))
        return equations, lib
