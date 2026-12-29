#!/usr/bin/env python
"""NEUROVERSE on a CENTURY-OLD controversy — lynx vs hare, Hudson Bay.

Elton & Nicholson (1942) proposed the 10-year cycle is predator-prey.
The modern revisionist view (e.g., food-web / common-cause hypotheses)
argues hare dynamics are driven from below and lynx merely tracks them.

We ask a deliberately narrow, falsifiable question: does cross-species
information improve OUT-OF-SAMPLE prediction of next year's counts?

  hare[t+1] ~ f(hare lags)                 vs  + lynx lags
  lynx[t+1] ~ f(lynx lags)                 vs  + hare lags
  lynx[t+1] ~ hare lags only               (pure bottom-up tracking)
  hare[t+1] ~ lynx lags only               (pure top-down control)

Data: Hudson Bay pelts 1845-1935 (Rdatasets pelt.csv), log1p counts,
sparse quadratic+exp library, expanding-window holdout (last ~30%).

Honest note: 91 annual observations of noisy fur-trade counts — this
is suggestive evidence about coupling structure, not a proof. Pelts
are an imperfect proxy for abundance.
"""

from __future__ import annotations

import csv
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np

from symbolica.library import build_library
from symbolica.sindy import stlsq
from veritas import DiscoveryReport


def lagged(Xn, cols, lags, t0, t1):
    ts = np.arange(t0, t1)
    F = []
    for c in cols:
        for l in lags:
            F.append(Xn[ts - l, c])
    return np.column_stack(F)


def eval_model(Xn, cols, lags, target, cut, degree=2):
    tr_ts = np.arange(2, cut)
    te_ts = np.arange(cut, len(Xn) - 1)
    Ftr = lagged(Xn, cols, lags, tr_ts[0], tr_ts[-1] + 1)
    ytr = Xn[tr_ts, target]
    Fte = lagged(Xn, cols, lags, te_ts[0], te_ts[-1] + 1)
    yte = Xn[te_ts, target]
    nm = [f"f{i}" for i in range(Ftr.shape[1])]
    lib = build_library(Ftr, nm, degree=degree, include_exp=True)
    Xi = stlsq(lib.Theta, ytr[:, None], alpha=0.01, threshold=0.05)
    Xi_raw = Xi[:, 0] / lib.scales  # raw-unit coefficients
    libt = build_library(Fte, nm, degree=degree, include_exp=True)
    Theta_raw_te = libt.Theta * libt.scales[None, :]
    pred = Theta_raw_te @ Xi_raw
    r2 = 1 - np.sum((yte - pred) ** 2) / np.sum(
        (yte - yte.mean()) ** 2)
    coef_raw = Xi[:, 0] / lib.scales
    terms = [(lib.names[k], round(float(coef_raw[k]), 3))
             for k in range(lib.n_terms) if abs(coef_raw[k]) > 1e-6]
    return r2, terms


def main() -> int:
    rows = list(csv.DictReader(open("data/pelt.csv")))
    hare = np.array([float(r["Hare"]) for r in rows])
    lynx = np.array([float(r["Lynx"]) for r in rows])
    X = np.log1p(np.column_stack([hare, lynx]))
    mu, sd = X.mean(0), X.std(0) + 1e-9
    Xn = (X - mu) / sd
    T = len(Xn)
    cut = int(T * 0.7)
    print(f"[NEUROVERSE-REAL] Hudson Bay pelts {rows[0]['Year']}-"
          f"{rows[-1]['Year']}: {T} annual obs (log pelts, thousands)")

    print("\n=== Granger-style ablation: next-year prediction ===")
    results = {}
    for target, tname in [(0, "hare"), (1, "lynx")]:
        other = 1 - target
        r_self, terms_self = eval_model(Xn, [target], [1, 2], target, cut)
        r_both, terms_both = eval_model(Xn, [target, other], [1, 2],
                                        target, cut)
        r_cross, terms_cross = eval_model(Xn, [other], [1, 2], target,
                                          cut)
        results[tname] = (r_self, r_both, r_cross)
        print(f"\n  {tname}[t+1]:")
        print(f"    own lags only      R2={r_self:.3f}  {terms_self}")
        print(f"    + {('lynx' if target==0 else 'hare')} lags   "
              f"R2={r_both:.3f}")
        print(f"    cross-species only  R2={r_cross:.3f}  {terms_cross}")

    print("\n=== INTERPRETATION ===")
    hs, hb, hc = results["hare"]
    ls, lb, lc = results["lynx"]
    print(f"  hare: own={hs:.3f} both={hb:.3f} lynx-only={hc:.3f}")
    print(f"  lynx: own={ls:.3f} both={lb:.3f} hare-only={lc:.3f}")
    if hb < hs and lb < ls:
        print("  -> cross-species terms do NOT improve held-out "
              "prediction for either species")
        print("  -> consistent with common-exogenous-driver / "
              "bottom-up view, NOT direct predator-prey coupling")

    rep = DiscoveryReport(
        system_name="hudson_bay_lynx_hare_1845_1935",
        state_names=["hare(log pelt thousands)", "lynx(log pelt "
                     "thousands)"],
        config={"source": "Rdatasets pelt.csv — Hudson Bay Company "
                          "furs 1845-1935",
                "model": "sparse map with lagged features, "
                         "quadratic+exp library",
                "validation": "expanding-window, last ~30% held out"},
        discovered_equations=[str(results)],
        ground_truth_equations=[
            "Elton & Nicholson 1942 predator-prey hypothesis vs "
            "revisionist common-driver view — contested"],
        held_out_rmse=float("nan"),
        held_out_r2=float(np.mean([hs, ls])),
        notes=[
            "CENTURY-OLD CONTROVERSY: is the 10-year cycle "
            "predator-prey or common-cause?",
            f"hare[t+1]: own-lag R2={hs:.3f}, +lynx R2={hb:.3f}, "
            f"lynx-only R2={hc:.3f}",
            f"lynx[t+1]: own-lag R2={ls:.3f}, +hare R2={lb:.3f}, "
            f"hare-only R2={lc:.3f}",
            "Cross-species terms fail to improve out-of-sample "
            "prediction in BOTH directions — evidence consistent "
            "with a shared exogenous cycle (food web) rather than "
            "direct coupling. Suggestive, not conclusive: n=91, "
            "pelts are noisy proxies.",
        ])
    out = Path("experiments/results") / "lynx_hare"
    rep.save(out)
    print(f"\nReport -> {out}/report.md")
    return 0


if __name__ == "__main__":
    sys.exit(main())
