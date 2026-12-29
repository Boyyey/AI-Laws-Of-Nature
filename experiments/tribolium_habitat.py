#!/usr/bin/env python
"""NEUROVERSE BIFURCATION TEST 3 — Tribolium habitat-size forcing.

Data Sets 8 & 10 (Henson et al. 1999, 2002): beetle populations under
time-varying habitat size — constant 20 g vs alternating regimes
(28g/12g, 32g/8g, period-4 32-32-8-8). Habitat size is recorded per
census, so the discovered law is NON-AUTONOMOUS:

    X[n+1] = F(L, P, A, h_t)

where h_t is the habitat size that generation. This tests whether the
engine can discover a law with an explicit time-varying environmental
driver — closer to real ecology than any autonomous map.

Validation: leave-one-treatment-group-out across habitat regimes.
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


def load_habitat_datasets(path: str):
    """Return list of groups: dict(name, series=[(hab_per_step, X)]).

    Each series: X (n,3) counts, h (n,) habitat size aligned per census.
    """
    wb = openpyxl.load_workbook(path, read_only=True)
    groups = []

    # DS8: cols A=HS, B=IC, C=rep, D=week, E=habitat, F,G,H = L,P,A
    ws = wb["Data Set 8"]
    g8 = defaultdict(list)
    for r in ws.iter_rows(min_row=2, values_only=True):
        if r[0] is None:
            continue
        key = (int(r[0]), int(r[1]), int(r[2]))
        g8[key].append((float(r[3]), float(r[4]),
                        np.array([float(r[5]), float(r[6]),
                                  float(r[7])])))
    for (hs, ic, rep), rows in g8.items():
        rows.sort(key=lambda z: z[0])
        h = np.array([z[1] for z in rows])
        X = np.array([z[2] for z in rows])
        groups.append({"dataset": "DS8", "group": f"HS{hs}_IC{ic}_r{rep}",
                       "series": [(h, X)]})

    # DS10: cols A=trt, B=rep, C=week, D=habitat, E,F,G = L,P,A
    ws = wb["Data Set 10"]
    g10 = defaultdict(list)
    for r in ws.iter_rows(min_row=2, values_only=True):
        if r[0] is None:
            continue
        key = (int(r[0]), int(r[1]))
        g10[key].append((float(r[2]), float(r[3]),
                         np.array([float(r[4]), float(r[5]),
                                   float(r[6])])))
    for (trt, rep), rows in g10.items():
        rows.sort(key=lambda z: z[0])
        h = np.array([z[1] for z in rows])
        X = np.array([z[2] for z in rows])
        groups.append({"dataset": "DS10", "group": f"T{trt}_r{rep}",
                       "series": [(h, X)]})

    return groups


def augment(h, X, mu, sd):
    """[logL,logP,logA,h_norm] standardized."""
    Xl = np.log1p(np.clip(X, 0, None))
    aug = np.column_stack([Xl, h])
    return (aug - mu) / sd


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
    groups = load_habitat_datasets(path)
    print(f"[NEUROVERSE-BIFURCATION-3] habitat forcing: "
          f"{len(groups)} replicate series")
    hs = sorted({round(float(h),1) for g in groups for h,_ in g["series"]
                 for h in h})
    print(f"  habitat levels observed: {hs}")

    # global normalization over all rows
    all_aug = []
    for g in groups:
        for h, X in g["series"]:
            all_aug.append(np.column_stack(
                [np.log1p(np.clip(X, 0, None)), h]))
    A = np.vstack(all_aug)
    mu, sd = A.mean(0), A.std(0) + 1e-9
    names = ["x0", "x1", "x2", "x3"]  # x3 = habitat size

    # LOTO by habitat *treatment group* (DS8 HS level, DS10 trt)
    print("\n=== LEAVE-ONE-GROUP-OUT ===")
    # define groups by (dataset, treatment label)
    def group_label(g):
        if g["dataset"] == "DS8":
            return "DS8_HS" + g["group"].split("_")[0][2:]
        return "DS10_T" + g["group"].split("_")[0][1:]

    labels = sorted({group_label(g) for g in groups})
    results = {}
    for held in labels:
        train_Z, test_series = [], []
        for g in groups:
            if group_label(g) == held:
                test_series.extend(g["series"])
            else:
                for h, X in g["series"]:
                    train_Z.append(augment(h, X, mu, sd))
        Ztr = np.vstack(train_Z)
        eqs, lib = discover_map(Ztr, names, degree=2, alpha=0.01,
                                threshold=0.05, include_exp=True)
        ss_res = ss_tot = 0.0
        for h, X in test_series:
            Zs = augment(h, X, mu, sd)
            Zin, Zout = Zs[:-1], Zs[1:]
            P = predict_next(eqs, Zin)
            T = Zout[:, :3]
            ss_res += float(np.sum((T - P) ** 2))
            ss_tot += float(np.sum((T - T.mean(0)) ** 2))
        r2 = 1 - ss_res / ss_tot if ss_tot > 0 else float("nan")
        results[held] = r2
        print(f"  held-out {held}: one-step R2 = {r2:.4f}")

    # final model on everything
    Zall = np.vstack([augment(h, X, mu, sd)
                      for g in groups for h, X in g["series"]])
    eqs_all, lib_all = discover_map(Zall, names, degree=2, alpha=0.01,
                                    threshold=0.05, include_exp=True)
    print(f"\n=== FINAL MAP F(L,P,A,h) ({lib_all.n_terms} terms) ===")
    for j, lbl in enumerate(["dL", "dP", "dA"]):
        print(f"  d{lbl}/dn = {eqs_all[j].expression_str()[:150]}")
    print("  (x3=habitat is exogenous — its fitted equation is ignored)")

    rep = DiscoveryReport(
        system_name="tribolium_habitat_forcing_ds8_ds10",
        state_names=["L(log)", "P(log)", "A(log)", "habitat_g"],
        config={"source": "Beetle Team DS8+DS10 — time-varying habitat "
                          "size (Henson et al. 1999/2002)",
                "degree": 2, "include_exp": True,
                "validation": "leave-one-treatment-group-out"},
        discovered_equations=[e.expression_str() for e in eqs_all],
        ground_truth_equations=["LPM with habitat-size dependent "
                                "carrying capacity"],
        held_out_rmse=float("nan"),
        held_out_r2=float(np.nanmean(list(results.values()))),
        notes=[
            "Non-autonomous discovery: habitat size h_t is a per-census "
            "input, so the map is F(L,P,A,h_t) — an environmental "
            "driver discovered from data, not assumed.",
            "LOTO R2 per habitat group: "
            + ", ".join(f"{k}:{v:.3f}" for k, v in sorted(results.items())),
            "DS8 alternates 28g/12g or 32g/8g; DS10 period-4 "
            "32-32-8-8 vs constant 20g — tests whether one law handles "
            "periodic forcing.",
        ])
    out = Path("experiments/results") / "tribolium_habitat"
    rep.save(out)
    print(f"\nReport -> {out}/report.md")
    return 0


if __name__ == "__main__":
    sys.exit(main())
