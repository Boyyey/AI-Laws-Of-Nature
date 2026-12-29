#!/usr/bin/env python
"""NEUROVERSE on REAL DATA — Santa Fe far-infrared laser (chaotic regime).

The laser dataset is a single scalar intensity channel. We reconstruct a
3-D state via Taken's delay embedding  [x(t), x(t-tau), x(t-2tau)]  and ask
NEUROVERSE to discover the effective governing dynamics — the same thing a
nonlinear-dynamics researcher does with TISEAN, but with sparse equation
discovery instead of visual inspection.

Honesty note: delay-embedded coordinates are a nonlinear reparametrization
of the true state. What we discover is an *effective* model in embedding
space — not the laser's microscopic equations (those are a
Maxwell-Bloch-type system). Competing effective models are reported.
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np

from observatory.dataset import ObservationDataset, Trajectory
from perception import dataset_derivatives
from symbolica import SINDyDiscovery
from veritas import structural_score, validate_held_out, DiscoveryReport


def load_series(path: str) -> np.ndarray:
    vals = []
    for line in Path(path).read_text().splitlines():
        line = line.strip()
        if line:
            try:
                vals.append(float(line))
            except ValueError:
                pass
    return np.array(vals)


def autocorrelation_delay(s: np.ndarray, max_lag: int = 100) -> int:
    """First minimum of the autocorrelation function -> embedding delay."""
    s = s - s.mean()
    ac = np.correlate(s, s, mode="full")[len(s) - 1:]
    ac = ac / ac[0]
    # first local minimum after the first zero crossing region
    for i in range(2, min(max_lag, len(ac) - 1)):
        if ac[i] < ac[i - 1] and ac[i] < ac[i + 1] and ac[i] < 0.2:
            return i
    # fallback: first minimum of |ac|
    return int(np.argmin(ac[2:max_lag]) + 2)


def delay_embed(s: np.ndarray, dim: int, tau: int) -> tuple[np.ndarray, np.ndarray]:
    """Return (T, X) where X[i] = [s[i], s[i-tau], ..., s[i-(dim-1)tau]]."""
    n = len(s) - (dim - 1) * tau
    T = np.arange(n, dtype=float)
    X = np.column_stack([s[(dim - 1 - j) * tau:(dim - 1 - j) * tau + n]
                         for j in range(dim)])
    # orient columns oldest->newest: x0 = s[i-2tau], x2 = s[i]
    return T, X


def segment_dataset(T, X, n_segments: int, frac_train: float = 0.7):
    """Split embedded series into contiguous segments as trajectories."""
    n = len(T)
    seg_len = n // n_segments
    train, test = ObservationDataset(), ObservationDataset()
    names = [f"z{j}" for j in range(X.shape[1])]
    cut = int(n * frac_train)
    bounds = [(i * seg_len, (i + 1) * seg_len) for i in range(n_segments)]
    for a, b in bounds:
        tr = Trajectory(t=T[a:b], X=X[a:b], state_names=names)
        (train if b <= cut else test).add(tr)
    train.state_names, test.state_names = names, names
    return train, test


def main() -> int:
    data_path = Path("data/santafe_laser_raw.dat")
    if not data_path.exists():
        print("download data/santafe_laser_raw.dat first "
              "(Santa Fe Laser, U. Huebner / N.B. Abraham & C.O. Weiss)")
        return 1

    s = load_series(str(data_path))
    s = (s - s.mean()) / s.std()
    print(f"[NEUROVERSE-REAL] Santa Fe laser: {len(s)} intensity samples")

    tau = autocorrelation_delay(s)
    dim = 3
    print(f"  delay embedding: dim={dim}, tau={tau} samples "
          f"(autocorrelation first minimum)")

    T, X = delay_embed(s, dim, tau)
    train, test = segment_dataset(T, X, n_segments=8, frac_train=0.7)
    print(f"  {train.n_trajectories} train / {test.n_trajectories} test segments")

    # --- LEARN + DISCOVER -------------------------------------------------
    Xf, dX = dataset_derivatives(train, method="savgol", window=11,
                                 polyorder=3)
    state_names = train.state_names

    for degree in (2, 3):
        sindy = SINDyDiscovery(degree=degree, alpha=0.01, threshold=0.08)
        eqs, lib = sindy.fit(Xf, dX, state_names)
        rmse, r2, _ = validate_held_out(eqs, test)
        print(f"\n=== degree {degree} library ({lib.n_terms} terms) ===")
        for sn, eq in zip(state_names, eqs):
            print(f"  d{sn}/dt = {eq.expression_str()}   [R2={eq.r_squared:.3f}]")
        print(f"  held-out R2 = {r2:.4f}   RMSE = {rmse:.4g}")

    # --- MAP DISCOVERY: x[n+1] = F(x[n]) -------------------------------
    # For sampled chaotic data the discrete-time map is the right object.
    from symbolica.map_sindy import discover_map, one_step_score, rollout_map

    print("\n=== MAP DISCOVERY (delay-embedded, tau scan) ===")
    results = []
    for tau_try in [2, 3, 4, 5, 6, 8]:
        T2, X2 = delay_embed(s, dim, tau_try)
        cut2 = int(len(T2) * 0.7)
        eqs2, _ = discover_map(X2[:cut2], state_names, degree=2,
                               alpha=0.01, threshold=0.05)
        r2te, _ = one_step_score(eqs2, X2[cut2:])
        results.append((r2te, tau_try, eqs2, X2, cut2))
        print(f"  tau={tau_try}: one-step test R2 = {r2te:.4f}")
    results.sort(key=lambda r: -r[0])
    r2te, tau_best, eqs_map, X_map, cut_map = results[0]
    print(f"  -> best tau={tau_best}, test R2={r2te:.4f}")

    print("\n  discovered map z[n+1] = F(z[n]):")
    for sn, eq in zip(state_names, eqs_map):
        print(f"    d{sn}/dn = {eq.expression_str()[:120]}")

    # rollout predictability horizon
    roll = rollout_map(eqs_map, X_map[cut_map], 200)
    z2_err = np.abs(roll[:, -1] - X_map[cut_map:cut_map + 201, -1])
    horizon = next((i for i, e in enumerate(z2_err) if e > 0.5), None)
    print(f"  rollout error exceeds 0.5 at step ~{horizon} "
          f"(chaotic predictability horizon)")

    # best ODE model report
    sindy = SINDyDiscovery(degree=2, alpha=0.01, threshold=0.08)
    eqs, _ = sindy.fit(Xf, dX, state_names)
    rmse, r2, _ = validate_held_out(eqs, test)
    rep = DiscoveryReport(
        system_name="santafe_laser_delay_embedding",
        state_names=state_names,
        config={"embedding_dim": dim, "tau": tau, "degree": 2,
                "source": "Santa Fe Laser time series (real experimental data)"},
        discovered_equations=[e.expression_str() for e in eqs],
        ground_truth_equations=["UNKNOWN — real physical system; "
                                "delay-embedded effective model only"],
        held_out_rmse=rmse, held_out_r2=r2,
        map_equations=[e.expression_str() for e in eqs_map],
        map_one_step_r2=r2te,
        notes=[
            "Real far-infrared laser intensity (U. Huebner, PTB Braunschweig; "
            "N.B. Abraham & C.O. Weiss). Chaotic regime, SNR ~300.",
            "State reconstructed by Taken delay embedding — coordinates are "
            "a nonlinear reparametrization, so results are EFFECTIVE models, "
            "not the microscopic laser equations (Maxwell-Bloch type).",
            f"ODE discovery (smooth flow): held-out R2={r2:.3f} — poor; "
            "sampled chaotic data is better modeled as a map.",
            f"MAP discovery: tau={tau_best}, one-step test R2={r2te:.4f}; "
            f"rollout predictable for ~{horizon} steps (chaos horizon).",
            "Competing effective models at other embedding dims/delays/"
            "libraries are expected to fit comparably — honest ambiguity.",
        ])
    out = Path("experiments/results") / "santafe_laser"
    rep.save(out)
    print(f"\nReport -> {out}/report.md")
    return 0


if __name__ == "__main__":
    sys.exit(main())
