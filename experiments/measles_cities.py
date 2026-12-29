#!/usr/bin/env python
"""NEUROVERSE — measles across 7 English cities, 1948-1987.

Same pathogen, same reporting system, a 30x gradient in city population
(London 8.2M ... Newcastle 0.27M). Earn, Rohani, Bolker & Grenfell
(Nature 2001) argued city size (via birth rate -> susceptible
recruitment) controls whether epidemic dynamics are periodic or
chaotic. We test this model-free: discover a seasonal map per city and
ask whether the discovered LAW STRUCTURE changes with population.

    X[n+1] = F(I_t, I_{t-1}, I_{t-2}, sin wk, cos wk)

per city, then compare held-out R2 and equation structure across the
size gradient.
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np

from symbolica.map_sindy import discover_map
from symbolica.eval_terms import eval_term
from veritas import DiscoveryReport

CITIES = ["London", "Bristol", "Liverpool", "Manchester",
          "Newcastle", "Birmingham", "Sheffield"]
POP = np.array([8171000, 436000, 747500, 661000, 269400, 1105000,
                494000], dtype=float)  # from ewcit_pop.dat


def load_cities(path: str):
    data = {c: [] for c in CITIES}
    for line in open(path):
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        parts = line.split()
        if len(parts) < 10:
            continue
        for i, c in enumerate(CITIES):
            v = parts[3 + i]
            data[c].append(np.nan if v == "*" else float(v))
    return {c: np.array(v) for c, v in data.items()}


def build_state(cases, dim=3, seasonal=True):
    s = np.log1p(np.clip(cases, 0, None))
    s = (s - np.nanmean(s)) / (np.nanstd(s) + 1e-9)
    # interpolate short gaps
    nans = np.isnan(s)
    if nans.any():
        idx = np.arange(len(s))
        s[nans] = np.interp(idx[nans], idx[~nans], s[~nans])
    n = len(s) - (dim - 1) - 1
    cols = [s[(dim - 1 - j):(dim - 1 - j) + n] for j in range(dim)]
    if seasonal:
        idxs = np.arange((dim - 1), (dim - 1) + n)
        ph = 2 * np.pi * (idxs % 52) / 52.0  # weekly -> 52-wk year
        cols += [np.sin(ph), np.cos(ph)]
    return np.column_stack(cols)


def score_map(Z, degree=2):
    cut = int(len(Z) * 0.7)
    names = [f"x{j}" for j in range(Z.shape[1])]
    eqs, lib = discover_map(Z[:cut], names, degree=degree, alpha=0.01,
                            threshold=0.05, include_exp=True)
    Zin, Zout = Z[cut:-1], Z[cut + 1:]
    col = sum(t.coef * eval_term(t.name, Zin) for t in eqs[0].terms)
    tgt = Zout[:, 0]
    r2 = 1 - np.sum((tgt - col) ** 2) / np.sum(
        (tgt - tgt.mean()) ** 2)
    return r2, eqs, lib


def main() -> int:
    data = load_cities("data/ewcitmeas.dat")
    print("[NEUROVERSE-REAL] measles 7 cities 1948-1987 "
          "(weekly reports)\n")
    print(f"{'city':<12}{'pop(M)':>8} {'n':>5} {'heldR2':>8}  dyn-eq")
    rows = []
    all_eqs = {}
    for i, c in enumerate(CITIES):
        cases = data[c]
        Z = build_state(cases)
        r2, eqs, lib = score_map(Z)
        all_eqs[c] = eqs
        dyn = eqs[0].expression_str()
        print(f"{c:<12}{POP[i]/1e6:8.2f} {len(cases):5d} {r2:8.4f}  "
              f"{dyn[:90]}")
        rows.append((c, POP[i], r2, dyn))

    # population vs predictability
    pops = np.array([r[1] for r in rows])
    r2s = np.array([r[2] for r in rows])
    print(f"\n  corr(log pop, held-out R2) = "
          f"{np.corrcoef(np.log10(pops), r2s)[0,1]:.3f}")

    rep = DiscoveryReport(
        system_name="measles_7_cities_1948_1987",
        state_names=["I_t", "I_t-1", "I_t-2", "sin(wk)", "cos(wk)"],
        config={"source": "Bolker EEID ewcitmeas.dat — 7 English "
                          "cities weekly measles 1948-1987",
                "populations": dict(zip(CITIES, POP.tolist())),
                "validation": "last 30% per city"},
        discovered_equations={c: e[0].expression_str()
                              for c, e in all_eqs.items()},
        ground_truth_equations=[
            "Earn et al. 2001: city size -> birth rate -> susceptible "
            "recruitment -> periodic vs chaotic regimes"],
        held_out_rmse=float("nan"),
        held_out_r2=float(np.mean(r2s)),
        notes=[
            "Comparative law discovery: same pathogen/reporting, "
            "30x population gradient.",
            "Per-city held-out R2: "
            + ", ".join(f"{c}={r:.3f}" for c, _, r, _ in rows),
            f"corr(log10 pop, R2)={np.corrcoef(np.log10(pops), r2s)[0,1]:.3f}"
            " — near zero would mean city size does NOT modulate "
            "short-term predictability (one-step); regime differences "
            "may live in longer-horizon dynamics instead.",
        ])
    out = Path("experiments/results") / "measles_7cities"
    rep.save(out)
    print(f"\nReport -> {out}/report.md")
    return 0


if __name__ == "__main__":
    sys.exit(main())
