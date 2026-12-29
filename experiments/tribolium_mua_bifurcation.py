#!/usr/bin/env python
"""NEUROVERSE BIFURCATION TEST 2 — Tribolium Data Set 2 (mua gradient).

Data Set 2 manipulates adult mortality mua (0.04 ... 0.96) across two
genetic strains (RR, SS), 4 replicate cultures each, 40 biweekly
censuses — the mortality-driven half of the Beetle Team bifurcation
program (Dennis et al. 1997, J. Animal Ecology).

Same protocol as the cpa study: discover ONE map
X[n+1] = F(L, P, A, mua) and validate leave-one-treatment-out.
Strains are pooled (genotype is not a manipulated parameter here).

mua values (README): treatment 2-6 = 0.04, 0.27, 0.50, 0.73, 0.96;
treatment 1 = unmanipulated control (mua not set -> excluded from the
parameter map, reported separately).
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np
import openpyxl
from collections import defaultdict

from symbolica.map_sindy import discover_map
from symbolica.eval_terms import eval_term
from veritas import DiscoveryReport

MUA_OF_TREATMENT = {2: 0.04, 3: 0.27, 4: 0.50, 5: 0.73, 6: 0.96}


def load_ds2(path: str):
    """treatment -> list of X=(n,3) count arrays (all strains/reps)."""
    wb = openpyxl.load_workbook(path, read_only=True)
    ws = wb["Data Set 2"]
    groups = defaultdict(list)
    for r in ws.iter_rows(min_row=2, values_only=True):
        if r[0] is None:
            continue
        strain, trt, rep = int(r[0]), int(r[1]), int(r[2])
        groups[(trt, strain, rep)].append(
            (float(r[3]), np.array([float(r[4]), float(r[5]),
                                    float(r[6])])))
    out = defaultdict(list)
    for (trt, strain, rep), rows in groups.items():
        rows.sort(key=lambda z: z[0])
        out[trt].append(np.array([z[1] for z in rows]))
    return out


def prepare(series, mua, mu, sd):
    Z = []
    slices = []
    for X in series:
        Xl = np.log1p(np.clip(X, 0, None))
        aug = np.column_stack([Xl, np.full(len(Xl), mua)])
        aug_n = (aug - mu) / sd
        slices.append((len(Z), len(Z) + len(aug_n)))
        Z.append(aug_n)
    return np.vstack(Z), slices


def predict_next(eqs, Z_in):
    preds = np.zeros((len(Z_in), 3))
    for j in range(3):
        col = np.zeros(len(Z_in))
        for t in eqs[j].terms:
            col += t.coef * eval_term(t.name, Z_in)
        preds[:, j] = col
    return preds


def main() -> int:
    path = "data/tribolium.xlsx"
    data = load_ds2(path)
    print("[NEUROVERSE-BIFURCATION-2] Tribolium Data Set 2 (mua)")
    for trt in sorted(data):
        ns = [len(s) for s in data[trt]]
        print(f"  treatment {trt} (mua={MUA_OF_TREATMENT.get(trt)}): "
              f"{len(data[trt])} series x {ns} censuses")

    trts = [t for t in sorted(data) if t in MUA_OF_TREATMENT]

    # global normalization over parameterized treatments only
    allX = np.vstack([np.log1p(s) for t in trts for s in data[t]])
    allm = np.array([MUA_OF_TREATMENT[t] for t in trts
                     for s in data[t] for _ in range(len(s))])
    mu = np.concatenate([allX.mean(0), [allm.mean()]])
    sd = np.concatenate([allX.std(0), [allm.std()]]) + 1e-9
    names = ["x0", "x1", "x2", "x3"]  # x3 = mua

    print("\n=== LEAVE-ONE-TREATMENT-OUT (mua) ===")
    results = {}
    for held in trts:
        Ztr_parts = []
        for t in trts:
            if t == held:
                continue
            for X in data[t]:
                Xl = np.log1p(np.clip(X, 0, None))
                aug = np.column_stack(
                    [Xl, np.full(len(Xl), MUA_OF_TREATMENT[t])])
                Ztr_parts.append((aug - mu) / sd)
        Ztr = np.vstack(Ztr_parts)
        eqs, lib = discover_map(Ztr, names, degree=2, alpha=0.01,
                                threshold=0.05, include_exp=True)
        ss_res = ss_tot = 0.0
        for X in data[held]:
            Xl = np.log1p(np.clip(X, 0, None))
            aug = np.column_stack(
                [Xl, np.full(len(Xl), MUA_OF_TREATMENT[held])])
            Zs = (aug - mu) / sd
            Zin, Zout = Zs[:-1], Zs[1:]
            P = predict_next(eqs, Zin)
            T = Zout[:, :3]
            ss_res += float(np.sum((T - P) ** 2))
            ss_tot += float(np.sum((T - T.mean(0)) ** 2))
        r2 = 1 - ss_res / ss_tot if ss_tot > 0 else float("nan")
        results[held] = r2
        print(f"  held-out mua={MUA_OF_TREATMENT[held]} "
              f"(trt {held}): one-step R2 = {r2:.4f}")

    # final model on all parameterized treatments
    Zall_parts = []
    for t in trts:
        for X in data[t]:
            Xl = np.log1p(np.clip(X, 0, None))
            aug = np.column_stack(
                [Xl, np.full(len(Xl), MUA_OF_TREATMENT[t])])
            Zall_parts.append((aug - mu) / sd)
    eqs_all, lib_all = discover_map(np.vstack(Zall_parts), names,
                                    degree=2, alpha=0.01, threshold=0.05,
                                    include_exp=True)
    print(f"\n=== FINAL MAP on all mua treatments "
          f"({lib_all.n_terms} terms) ===")
    for j, lbl in enumerate(["dL", "dP", "dA", "dmua"]):
        print(f"  d{lbl}/dn = {eqs_all[j].expression_str()[:150]}")

    rep = DiscoveryReport(
        system_name="tribolium_ds2_mua_bifurcation",
        state_names=["L(log)", "P(log)", "A(log)", "mua"],
        config={"source": "Beetle Team Tribolium DS2 — adult mortality "
                          "gradient, 2 strains x 4 reps",
                "degree": 2, "include_exp": True,
                "validation": "leave-one-treatment-out"},
        discovered_equations=[e.expression_str() for e in eqs_all],
        ground_truth_equations=["LPM mechanistic model with mua "
                                "as bifurcation parameter"],
        held_out_rmse=float("nan"),
        held_out_r2=float(np.nanmean(list(results.values()))),
        notes=[
            "Second bifurcation axis: adult mortality mua instead of "
            "cannibalism cpa. If the engine learns parameter "
            "dependence correctly, LOTO should again succeed in the "
            "interior of the gradient.",
            "LOTO R2 per treatment: "
            + ", ".join(f"mua={MUA_OF_TREATMENT[k]}:{v:.3f}"
                        for k, v in sorted(results.items())),
            "Control treatment (trt 1) excluded: mua unmanipulated/"
            "unestimated.",
            "Series are shorter (40 weeks) than DS3/DS6 — noisier "
            "estimates expected; interpret R2 accordingly.",
        ])
    out = Path("experiments/results") / "tribolium_ds2_mua_bifurcation"
    rep.save(out)
    print(f"\nReport -> {out}/report.md")
    return 0


if __name__ == "__main__":
    sys.exit(main())
