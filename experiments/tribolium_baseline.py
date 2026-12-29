#!/usr/bin/env python
"""Baseline comparison — does SPARSITY drive cross-treatment generalization?

On Tribolium DS3 (cpa bifurcation series), compare three predictors of
next-generation (L,P,A) on leave-one-treatment-out:

  1. SPARSE  — NEUROVERSE map-SINDy (STLSQ on the term library)
  2. DENSE   — ordinary least squares on the SAME library (no sparsity)
  3. PERSIST — X[n+1] = X[n]

If sparse >> dense on unseen treatments, the discovered law's
generalization comes from parsimony itself — a methodological result,
not just a fit-quality result.
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np

from symbolica.map_sindy import discover_map
from symbolica.library import build_library
from experiments.tribolium_bifurcation import (load_ds3, prepare,
                                              predict_next,
                                              CPA_OF_TREATMENT)


def main() -> int:
    data = load_ds3("data/tribolium.xlsx")
    trts = sorted(data)
    allX = np.vstack([np.log1p(s[1]) for t in trts for s in data[t]])
    allc = np.array([s[0] for t in trts for s in data[t]
                     for _ in range(len(s[1]))])
    mu = np.concatenate([allX.mean(0), [allc.mean()]])
    sd = np.concatenate([allX.std(0), [allc.std()]]) + 1e-9
    names = ["x0", "x1", "x2", "x3"]

    print("DS3 leave-one-treatment-out: sparse vs dense vs persistence\n")
    print(f"{'held cpa':>8} {'sparse':>8} {'dense':>9} {'persist':>8}")
    rows = []
    for held in trts:
        train = [s for t in trts if t != held for s in data[t]]
        Ztr, _ = prepare(train, mu, sd)
        eqs, _ = discover_map(Ztr, names, degree=2, alpha=0.01,
                              threshold=0.05, include_exp=True)
        Zin_tr, Zout_tr = Ztr[:-1], Ztr[1:]
        lib_tr = build_library(Zin_tr, names, degree=2, include_exp=True)
        W, _, _, _ = np.linalg.lstsq(lib_tr.Theta, Zout_tr[:, :3],
                                     rcond=None)

        ss = ds = ps = tt = 0.0
        for cpa, X in data[held]:
            Xl = np.log1p(np.clip(X, 0, None))
            aug = np.column_stack([Xl, np.full(len(Xl), cpa)])
            Zs = (aug - mu) / sd
            Zin, Zout = Zs[:-1], Zs[1:]
            T = Zout[:, :3]
            Ps = predict_next(eqs, Zin)
            lib_t = build_library(Zin, names, degree=2, include_exp=True)
            Pd = lib_t.Theta @ W
            Pp = Zin[:, :3]
            ss += np.sum((T - Ps) ** 2)
            ds += np.sum((T - Pd) ** 2)
            ps += np.sum((T - Pp) ** 2)
            tt += np.sum((T - T.mean(0)) ** 2)
        r2s, r2d, r2p = 1 - ss / tt, 1 - ds / tt, 1 - ps / tt
        rows.append((CPA_OF_TREATMENT.get(held), r2s, r2d, r2p))
        print(f"{str(CPA_OF_TREATMENT.get(held)):>8} {r2s:8.4f} "
              f"{r2d:9.4f} {r2p:8.4f}")

    interior = [r for r in rows if r[0] is not None and 0.0 < r[0] <= 0.5]
    print("\nmean interior (0<cpa<=0.5): "
          f"sparse={np.mean([r[1] for r in interior]):.3f} "
          f"dense={np.mean([r[2] for r in interior]):.3f} "
          f"persist={np.mean([r[3] for r in interior]):.3f}")

    out = Path("experiments/results") / "tribolium_ds3_baselines"
    out.mkdir(parents=True, exist_ok=True)
    with open(out / "baseline_comparison.txt", "w") as f:
        f.write("DS3 LOTO: sparse vs dense vs persistence (log-space "
                "one-step R2)\n\n")
        for cpa, s_, d_, p_ in rows:
            f.write(f"cpa={cpa}: sparse={s_:.4f} dense={d_:.4f} "
                    f"persist={p_:.4f}\n")
        f.write(f"\ninterior mean: sparse={np.mean([r[1] for r in interior]):.4f}"
                f" dense={np.mean([r[2] for r in interior]):.4f}"
                f" persist={np.mean([r[3] for r in interior]):.4f}\n")
    print(f"\nsaved -> {out}/baseline_comparison.txt")
    return 0


if __name__ == "__main__":
    sys.exit(main())
