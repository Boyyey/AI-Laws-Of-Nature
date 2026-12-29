"""Candidate function library Theta(X) for SINDy.

Columns are candidate terms; rows are observations. For a d-dimensional
state we build one shared library over ALL observed variables, so every
equation can draw on interactions between every variable.
"""

from __future__ import annotations

from dataclasses import dataclass
from itertools import combinations_with_replacement

import numpy as np


@dataclass
class Library:
    Theta: np.ndarray          # normalized candidate matrix (n, p)
    names: list[str]           # term labels, e.g. "x0*x1", "sin(x2)"
    scales: np.ndarray         # column norms used for normalization
    degree: int

    @property
    def n_terms(self) -> int:
        return self.Theta.shape[1]

    def raw_coefficients(self, coef_norm: np.ndarray) -> np.ndarray:
        """Convert coefficients fit on the normalized library to raw units."""
        return coef_norm / self.scales


def _monomials(X: np.ndarray, degree: int) -> tuple[np.ndarray, list[str]]:
    """All monomials of total degree 0..degree over columns of X."""
    n, d = X.shape
    cols, names = [np.ones(n)], ["1"]
    for j in range(d):
        cols.append(X[:, j])
        names.append(f"x{j}")
    for deg in range(2, degree + 1):
        for combo in combinations_with_replacement(range(d), deg):
            term = np.ones(n)
            for j in combo:
                term = term * X[:, j]
            cols.append(term)
            names.append("*".join(f"x{j}" for j in combo))
    return np.column_stack(cols), names


def build_library(X: np.ndarray, state_names: list[str], degree: int = 2,
                  include_trig: bool = False, include_exp: bool = False
                  ) -> Library:
    """Construct the candidate library over all state variables."""
    X = np.asarray(X, dtype=float)
    Theta, names = _monomials(X, degree)

    if include_trig:
        cols, tnames = [], []
        for j, nm in enumerate(state_names):
            cols += [np.sin(X[:, j]), np.cos(X[:, j])]
            tnames += [f"sin({nm})", f"cos({nm})"]
        Theta = np.hstack([Theta, np.column_stack(cols)])
        names += tnames

    if include_exp:
        cols, enames = [], []
        for j, nm in enumerate(state_names):
            cols.append(np.exp(np.clip(X[:, j], -50, 50)))
            enames.append(f"exp({nm})")
        Theta = np.hstack([Theta, np.column_stack(cols)])
        names += enames

    scales = np.linalg.norm(Theta, axis=0)
    scales[scales == 0] = 1.0
    return Library(Theta=Theta / scales, names=names, scales=scales, degree=degree)
