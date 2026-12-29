"""Evaluate discovered term labels against state vectors.

Term names come from symbolica.library: "1", "x0", "x0*x1", "sin(x2)", ...
"""

from __future__ import annotations

import re

import numpy as np

_FUNC = {
    "sin": np.sin,
    "cos": np.cos,
    "exp": lambda a: np.exp(np.clip(a, -50, 50)),
}


def _parts(name: str) -> list[str]:
    return [p.strip() for p in re.split(r"\*(?![^(]*\))", name)]


def eval_term(name: str, X: np.ndarray) -> np.ndarray:
    """X: (n, d) -> (n,) column of term values.

    Overflow/invalid values are expected when a WRONG candidate equation is
    rolled out — they propagate as inf/nan and are handled upstream.
    """
    X = np.asarray(X, dtype=float)
    n = X.shape[0]
    if name == "1":
        return np.ones(n)
    col = np.ones(n)
    with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
        for part in _parts(name):
            m = re.fullmatch(r"(sin|cos|exp)\((x\d+)\)", part)
            if m:
                col = col * _FUNC[m.group(1)](X[:, int(m.group(2)[1:])])
            elif re.fullmatch(r"x\d+", part):
                col = col * X[:, int(part[1:])]
            else:
                raise ValueError(f"cannot parse term '{part}' in '{name}'")
    return col


def equation_rhs(equations, X: np.ndarray) -> np.ndarray:
    """Evaluate a list[DiscoveredEquation] as an ODE right-hand side.

    X: (n, d) -> (n, d) derivatives.
    """
    X = np.asarray(X, dtype=float)
    out = np.zeros_like(X)
    for j, eq in enumerate(equations):
        col = np.zeros(X.shape[0])
        for t in eq.terms:
            col += t.coef * eval_term(t.name, X)
        out[:, j] = col
    return out


def equation_rhs_point(equations, x: np.ndarray) -> np.ndarray:
    return equation_rhs(equations, x[None, :])[0]
