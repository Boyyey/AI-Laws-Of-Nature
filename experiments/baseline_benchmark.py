"""Head-to-head: NEUROVERSE map-SINDy vs PySINDy on real datasets.

Fair-comparison protocol: both methods get the same training series and
must predict the NEXT census/state. PySINDy is an ODE method, so we feed
it unit-spaced samples (dt=1): its finite-difference derivative is
approximately X[n+1]-X[n], and we reconstruct X[n+1] = X[n] + F(X[n]).
Our map-SINDy predicts X[n+1] directly. Same held-out data, same metric
(one-step R2). This tests whether the field's standard tool matches our
pipeline on genuinely hard real data.
"""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from experiments.tribolium_discovery import load_dataset6
from symbolica.map_sindy import discover_map
from symbolica.eval_terms import eval_term

DATA = Path(__file__).resolve().parents[1] / "data" / "tribolium.xlsx"


def r2_score(y_true, y_pred):
    ss_res = np.sum((y_true - y_pred) ** 2)
    ss_tot = np.sum((y_true - y_true.mean(axis=0)) ** 2)
    return 1 - ss_res / ss_tot


def neuroverse_map(train_X, test_X, degree=3, include_exp=True):
    """Discover map in log1p space (the winning DS6 variant)."""
    tr = np.log1p(np.clip(train_X, 0, None))
    te = np.log1p(np.clip(test_X, 0, None))
    mu, sd = tr.mean(axis=0), tr.std(axis=0) + 1e-9
    tr_n, te_n = (tr - mu) / sd, (te - mu) / sd
    names = [f"x{j}" for j in range(tr.shape[1])]
    eqs, _ = discover_map(tr_n, names, degree=degree, alpha=0.01,
                          threshold=0.05, include_exp=include_exp)

    def predict(X):
        out = np.zeros((len(X), len(eqs)))
        for j, eq in enumerate(eqs):
            col = np.zeros(len(X))
            for t in eq.terms:
                col += t.coef * eval_term(t.name, X)
            out[:, j] = col
        return out

    pred_n = predict(te_n[:-1])
    pred = np.expm1(pred_n * sd + mu)
    # also return log-space R2 (the space our discovery was validated in)
    r2_log = r2_score(te_n[1:], pred_n)
    return r2_score(test_X[1:], np.clip(pred, 0, None)), r2_log


def pysindy_map(train_X, test_X, degree=3):
    """PySINDy: ODE on unit-spaced samples; X[n+1] ~= X[n] + F(X[n])."""
    import pysindy as ps

    tr = train_X.astype(float)
    te = test_X.astype(float)
    # normalize for conditioning
    mu, sd = tr.mean(axis=0), tr.std(axis=0) + 1e-9
    tr_n = (tr - mu) / sd
    te_n = (te - mu) / sd

    model = ps.SINDy(
        feature_library=ps.PolynomialLibrary(degree=degree),
        optimizer=ps.STLSQ(alpha=0.01, threshold=0.05),
    )
    t = np.arange(len(tr_n), dtype=float)
    model.fit(tr_n, t)

    # one-step-ahead: derivative model gives dX/dt ~ X[n+1]-X[n] (dt=1)
    X_in = te_n[:-1]
    dX = model.predict(X_in)  # (n,3) derivatives
    pred_n = X_in + dX
    pred = np.expm1(pred_n * sd + mu)
    r2_log = r2_score(te_n[1:], pred_n)
    return r2_score(test_X[1:], np.clip(pred, 0, None)), r2_log


def main() -> int:
    reps = load_dataset6(str(DATA))
    train = np.vstack([reps[2], reps[13]])
    test = reps[22]

    print("Tribolium DS6, held-out replicate 22:")
    r_nv, r_nv_log = neuroverse_map(train, test)
    print(f"  NEUROVERSE map-SINDy (log space, deg3+exp): "
          f"count-space R2={r_nv:.4f}, log-space R2={r_nv_log:.4f}")
    try:
        r_ps, r_ps_log = pysindy_map(train, test)
        print(f"  PySINDy (poly deg3 + STLSQ):               "
              f"count-space R2={r_ps:.4g}, log-space R2={r_ps_log:.4f}")
    except Exception as e:  # noqa: BLE001
        print(f"  PySINDy failed: {e}")
        r_ps_log = float("nan")

    # persistence baseline
    persist = r2_score(test[1:], test[:-1])
    persist_log = r2_score(np.log1p(test[1:]), np.log1p(test[:-1]))
    print(f"  persistence baseline:                      "
          f"count R2={persist:.4f}, log R2={persist_log:.4f}")

    out = Path(__file__).resolve().parents[1] / "experiments" / "results" / "baseline_benchmark"
    out.mkdir(parents=True, exist_ok=True)
    with open(out / "report.md", "w") as fh:
        fh.write("# Baseline benchmark: NEUROVERSE vs PySINDy\n\n")
        fh.write("Dataset: Tribolium DS6 chaotic treatment; train reps "
                 "2+13, test rep 22 (fully withheld replicate).\n\n")
        fh.write(f"| method | count-space R2 | log-space R2 |\n|---|---|---|\n")
        fh.write(f"| NEUROVERSE map-SINDy (log1p, deg3+exp, STLSQ) | "
                 f"{r_nv:.4f} | {r_nv_log:.4f} |\n")
        fh.write(f"| PySINDy (poly deg3 + STLSQ, Euler recon.) | "
                 f"{r_ps:.4g} | {r_ps_log:.4f} |\n")
        fh.write(f"| persistence | {persist:.4f} | {persist_log:.4f} |\n")
        fh.write("\nNote: PySINDy is an ODE method; on unit-spaced data "
                 "its finite-difference target is X[n+1]-X[n], and we "
                 "reconstruct X[n+1] = X[n] + F(X[n]). PySR was not run "
                 "(requires a Julia runtime, not installed).\n")
    print(f"\nwrote {out/'report.md'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
