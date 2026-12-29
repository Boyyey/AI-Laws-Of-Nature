"""Model comparison — keep competing hypotheses instead of one winner."""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from symbolica.sindy import DiscoveredEquation


@dataclass
class ModelScore:
    equation: DiscoveredEquation
    state_name: str
    aic: float
    complexity: int
    description: str = ""


def akaike_aic(n: int, k: int, mse: float) -> float:
    """AIC for least-squares fit: n*log(mse) + 2k  (up to constants)."""
    mse = max(mse, 1e-12)
    return n * np.log(mse) + 2 * k


def compare_models(equations_per_state: list[list[DiscoveredEquation]],
                   X: np.ndarray, dX: np.ndarray) -> dict[str, list[ModelScore]]:
    """Score alternative equation sets (e.g. different thresholds/degrees).

    equations_per_state: list over model variants; each variant is a list of
    DiscoveredEquation (one per state).
    Returns {state_name: [ModelScore,...]} sorted by AIC.
    """
    n = X.shape[0]
    out: dict[str, list[ModelScore]] = {}
    n_states = len(equations_per_state[0])
    state_names = [e.state_name for e in equations_per_state[0]]

    for j, sname in enumerate(state_names):
        scores = []
        for variant in equations_per_state:
            eq = variant[j]
            # refit MSE of this equation's terms on the data
            pred = np.zeros(n)
            import re
            for t in eq.terms:
                # evaluate term column from its name against X
                col = _eval_term_column(t.name, X)
                pred += t.coef * col
            mse = float(np.mean((dX[:, j] - pred) ** 2))
            k = eq.n_terms
            scores.append(ModelScore(
                equation=eq, state_name=sname,
                aic=akaike_aic(n, k, mse), complexity=k,
                description=eq.expression_str(),
            ))
        out[sname] = sorted(scores, key=lambda s: s.aic)
    return out


def _eval_term_column(name: str, X: np.ndarray) -> np.ndarray:
    import re
    n, d = X.shape
    if name == "1":
        return np.ones(n)
    col = np.ones(n)
    for part in re.split(r"\*(?![^(]*\))", name):
        part = part.strip()
        m = re.fullmatch(r"(sin|cos|exp)\((x\d+)\)", part)
        if m:
            j = int(m.group(2)[1:])
            v = X[:, j]
            col *= {"sin": np.sin, "cos": np.cos, "exp": lambda a: np.exp(np.clip(a, -50, 50))}[m.group(1)](v)
        elif re.fullmatch(r"x\d+", part):
            col *= X[:, int(part[1:])]
        else:
            raise ValueError(f"bad term '{part}'")
    return col
