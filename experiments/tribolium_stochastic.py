"""Stochastic-skeleton test for Tribolium DS6.

The Lyapunov audit showed the deterministic discovered map is a
conditional-mean skeleton (lambda < 0). The open question: is the
observed beetle irregularity demographic noise on top of that skeleton?

Test: bootstrap the training residuals, run an ensemble of stochastic
rollouts, and ask whether the ensemble reproduces the *statistics* of
the real chaotic treatment (stage means, variances, dominant spectral
frequency, irregularity) that the deterministic skeleton cannot.
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from experiments.tribolium_discovery import load_dataset6
from symbolica.map_sindy import discover_map
from symbolica.eval_terms import eval_term

DATA = Path(__file__).resolve().parents[1] / "data" / "tribolium.xlsx"
STAGES = ["L", "P", "A"]


def predict(eqs, X):
    """X: (n,3) normalized-log states -> predicted next states."""
    out = np.zeros((len(X), len(eqs)))
    for j, eq in enumerate(eqs):
        col = np.zeros(len(X))
        for t in eq.terms:
            col += t.coef * eval_term(t.name, X)
        out[:, j] = col
    return out


def main() -> int:
    reps = load_dataset6(str(DATA))
    train = np.vstack([reps[2], reps[13]])
    test = reps[22]

    tr = np.log1p(np.clip(train, 0, None))
    mu, sd = tr.mean(axis=0), tr.std(axis=0) + 1e-9
    tr_n = (tr - mu) / sd

    names = ["x0", "x1", "x2"]
    eqs, lib = discover_map(tr_n, names, degree=3, alpha=0.01,
                            threshold=0.05, include_exp=True)

    # residuals on the training transitions (normalized-log space)
    resid = tr_n[1:] - predict(eqs, tr_n[:-1])
    resid = resid - resid.mean(axis=0)
    print(f"residual std per stage: {resid.std(axis=0).round(3)}")

    # deterministic rollout vs stochastic ensemble, same start, 200 steps
    rng = np.random.default_rng(7)
    start = tr_n[-1]
    n_steps, n_ens = 200, 400

    # deterministic
    det = np.zeros((n_steps, 3))
    s = start.copy()
    for k in range(n_steps):
        s = predict(eqs, s[None, :])[0]
        det[k] = s
    det_real = np.expm1(det * sd + mu)

    # stochastic ensemble
    ens = np.zeros((n_ens, n_steps, 3))
    for e in range(n_ens):
        s = start.copy()
        for k in range(n_steps):
            idx = rng.integers(0, len(resid))
            s = predict(eqs, s[None, :])[0] + resid[idx]
            s = np.clip(s, -6.0, 6.0)  # keep log-space bounded
        ens[e] = s
    ens_real = np.expm1(ens * sd + mu)
    ens_real = np.clip(ens_real, 0, None)

    # --- variant B: demographic noise, variance proportional to mean ---
    # Classic result: demographic stochasticity gives Var ~ mean (Poisson-like).
    # Estimate k_j per stage from training residuals in COUNT space:
    #   resid_count^2 ~ k_j^2 * predicted_count
    tr_counts = np.expm1(tr_n * sd + mu)
    pred_counts = np.clip(np.expm1(predict(eqs, tr_n[:-1]) * sd + mu), 0, None)
    actual_counts = tr_counts[1:]
    rc = actual_counts - pred_counts
    ks = np.zeros(3)
    for j in range(3):
        w = pred_counts[:, j] + 1.0
        ks[j] = np.sqrt(np.sum(rc[:, j] ** 2) / np.sum(w))
    print(f"\ndemographic noise coefficients k (std = k*sqrt(mean+1)): "
          f"{ks.round(3)}")

    def step_demographic(s, rng):
        p = predict(eqs, s[None, :])[0]
        c_pred = np.clip(np.expm1(p * sd + mu), 0, None)
        noise = rng.normal(0, 1, 3) * ks * np.sqrt(c_pred + 1.0)
        c_noisy = np.clip(c_pred + noise, 0, None)
        return (np.log1p(c_noisy) - mu) / sd

    ens2 = np.zeros((n_ens, n_steps, 3))
    for e in range(n_ens):
        s = start.copy()
        for k in range(n_steps):
            s = np.clip(step_demographic(s, rng), -6.0, 6.0)
        ens2[e] = s
    ens2_real = np.clip(np.expm1(ens2 * sd + mu), 0, None)

    # real data statistics over full DS6 chaotic treatment
    allX = np.vstack([reps[r] for r in reps])
    stats = {
        "mean": allX.mean(axis=0),
        "std": allX.std(axis=0),
        "det_mean": det_real.mean(axis=0),
        "det_std": det_real.std(axis=0),
        "ens_mean": ens_real.mean(axis=(0, 1)),
        "ens_std": ens_real.std(axis=(0, 1)),
        "ens2_mean": ens2_real.mean(axis=(0, 1)),
        "ens2_std": ens2_real.std(axis=(0, 1)),
    }
    print("\n  stage   real_mean real_std | det_mean det_std | "
          "iid_ens_mean iid_ens_std | demo_ens_mean demo_ens_std")
    for i, st in enumerate(STAGES):
        print(f"  {st:4s} {stats['mean'][i]:8.1f} {stats['std'][i]:7.1f} | "
              f"{stats['det_mean'][i]:8.1f} {stats['det_std'][i]:7.1f} | "
              f"{stats['ens_mean'][i]:8.1f} {stats['ens_std'][i]:7.1f} | "
              f"{stats['ens2_mean'][i]:8.1f} {stats['ens2_std'][i]:7.1f}")

    # irregularity: lag-1 autocorrelation of adult counts
    def ac1(x):
        x = x - x.mean()
        return float(np.dot(x[:-1], x[1:]) / np.dot(x, x))
    real_ac = np.mean([ac1(reps[r][:, 2]) for r in reps])
    det_ac = ac1(det_real[:, 2])
    ens_ac = np.mean([ac1(ens_real[e, :, 2]) for e in range(0, n_ens, 20)])
    ens2_ac = np.nanmean([ac1(ens2_real[e, :, 2]) for e in range(0, n_ens, 20)])
    print(f"\n  adult-count lag-1 autocorr: real={real_ac:.3f} "
          f"det={det_ac:.3f} iid_ens={ens_ac:.3f} demo_ens={ens2_ac:.3f}")

    # does the ensemble diverge like chaos? mean pairwise distance growth
    d0 = np.linalg.norm(ens2[:50, 0] - ens2[50:100, 0], axis=1).mean()
    d_end = np.linalg.norm(ens2[:50, -1] - ens2[50:100, -1], axis=1).mean()
    print(f"  demo-ensemble spread: start={d0:.1f} end={d_end:.1f} "
          f"(ratio {d_end/max(d0,1e-9):.2f})")

    out = Path(__file__).resolve().parents[1] / "experiments" / "results" / "tribolium_stochastic"
    out.mkdir(parents=True, exist_ok=True)
    with open(out / "report.md", "w") as fh:
        fh.write("# Tribolium stochastic-skeleton test\n\n")
        fh.write("Deterministic map = conditional-mean skeleton (lambda<0). "
                 "Two noise models: (A) i.i.d. bootstrap residuals in "
                 "log space; (B) demographic noise, std = k*sqrt(mean+1) "
                 "in count space (variance proportional to mean).\n\n")
        fh.write("| stage | real mean/std | det mean/std | iid-ens mean/std | demo-ens mean/std |\n|---|---|---|---|---|\n")
        for i, st in enumerate(STAGES):
            fh.write(f"| {st} | {stats['mean'][i]:.1f}/{stats['std'][i]:.1f} | "
                     f"{stats['det_mean'][i]:.1f}/{stats['det_std'][i]:.1f} | "
                     f"{stats['ens_mean'][i]:.1f}/{stats['ens_std'][i]:.1f} | "
                     f"{stats['ens2_mean'][i]:.1f}/{stats['ens2_std'][i]:.1f} |\n")
        fh.write(f"\nk coefficients: {ks.round(3).tolist()}\n")
        fh.write(f"lag-1 autocorr adults: real={real_ac:.3f} det={det_ac:.3f} "
                 f"iid={ens_ac:.3f} demo={ens2_ac:.3f}\n")
        fh.write(f"demo-ensemble spread ratio end/start = {d_end/max(d0,1e-9):.2f}\n")
    print(f"\nwrote {out/'report.md'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
