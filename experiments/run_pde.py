#!/usr/bin/env python
"""NEUROVERSE PDE discovery: weak-form SINDy on hidden PDEs."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np

PDE_TRUTHS = {
    "burgers":    ("u_t = -1*u*u_x + {nu}*u_xx", {"u*u_x": -1.0, "u_xx": "nu"}),
    "fisher_kpp": ("u_t = {D}*u_xx + {r}*u - {r}*u^2",
                   {"u_xx": "D", "u": "r", "u^2": "-r"}),
}

PDE_DEFAULTS = {
    "burgers":    {"nu": 0.01, "L": 2.0, "Nx": 256, "Nt": 100, "T": 2.0},
    "fisher_kpp": {"D": 0.1, "r": 1.0, "L": 10.0, "Nx": 256, "Nt": 100, "T": 5.0},
}

PDE_CANDIDATES = {
    "burgers":    ["u*u_x", "u_xx", "u_x", "u", "u^2", "u^3", "1"],
    "fisher_kpp": ["u_xx", "u", "u^2"],   # parsimonious library
}


def main() -> int:
    p = argparse.ArgumentParser(description="Discover PDEs via weak SINDy")
    p.add_argument("--pde", default="burgers", choices=sorted(PDE_TRUTHS))
    p.add_argument("--noise", type=float, default=0.0)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--bx", type=int, default=0, help="x test bumps (0=auto)")
    p.add_argument("--bt", type=int, default=0, help="t test bumps (0=auto)")
    p.add_argument("--threshold", type=float, default=0.05)
    p.add_argument("--nu", type=float, default=None, help="burgers viscosity")
    p.add_argument("--D", type=float, default=None, help="fisher diffusion")
    p.add_argument("--r", type=float, default=None, help="fisher growth rate")
    p.add_argument("--T", type=float, default=None, help="end time")
    p.add_argument("--L", type=float, default=None, help="domain length")
    p.add_argument("--candidates", default="",
                   help="comma-separated candidate terms (default: per-PDE)")
    p.add_argument("--full-library", action="store_true",
                   help="use the full generic candidate library")
    args = p.parse_args()

    from universe.pdes import simulate_pde
    from symbolica.weak_sindy import weak_sindy

    cfg = dict(PDE_DEFAULTS[args.pde])
    for k in ("nu", "D", "r", "L", "T"):
        v = getattr(args, k, None)
        if v is not None:
            cfg[k] = v

    if args.pde == "burgers":
        x, t, U = simulate_pde("burgers", nu=cfg["nu"], L=cfg["L"],
                               Nx=cfg["Nx"], Nt=cfg["Nt"], T=cfg["T"],
                               seed=args.seed)
    else:
        x, t, U = simulate_pde("fisher_kpp", D=cfg["D"], r=cfg["r"], L=cfg["L"],
                               Nx=cfg["Nx"], Nt=cfg["Nt"], T=cfg["T"],
                               seed=args.seed)
    if args.noise > 0:
        rng = np.random.default_rng(args.seed + 1)
        U = U + rng.normal(0, args.noise, size=U.shape)

    if args.candidates:
        cand = [c.strip() for c in args.candidates.split(",") if c.strip()]
    elif args.full_library:
        cand = None
    else:
        cand = PDE_CANDIDATES[args.pde]

    bx = args.bx or (6 if args.pde == "burgers" else 8)
    bt = args.bt or (6 if args.pde == "burgers" else 8)

    print(f"[NEUROVERSE-PDE] {args.pde}: grid {cfg['Nx']}x{cfg['Nt']}, "
          f"noise={args.noise}, library={cand or 'full'}")
    d = weak_sindy(x, t, U, candidate_names=cand,
                   nx_bumps=bx, nt_bumps=bt, threshold=args.threshold)

    truth_str, expected = PDE_TRUTHS[args.pde]
    truth_str = truth_str.format(**cfg)

    print("\n=== DISCOVERED ===")
    print(f"  u_t = {d.expression}")
    print(f"  (weak residual: {d.residual:.4f}, {d.n_tests} test functions)")
    print("\n=== GROUND TRUTH (hidden during discovery) ===")
    print(f"  {truth_str}")

    # VERITAS: compare coefficients
    params = ({"nu": cfg["nu"]} if args.pde == "burgers"
              else {"D": cfg["D"], "r": cfg["r"]})
    coef = dict(d.terms)
    errors = {}
    for term, spec in expected.items():
        if isinstance(spec, str):
            sign = -1.0 if spec.startswith("-") else 1.0
            target = sign * params[spec.lstrip("-")]
        else:
            target = spec
        errors[term] = abs(coef.get(term, 0.0) - target)
    required = set(expected)
    found_required = required & set(coef)
    spurious = {k: v for k, v in coef.items() if k not in required}
    print("\n=== VERITAS ===")
    for term, err in errors.items():
        print(f"  |c({term}) - truth| = {err:.4f}")
    print(f"  missing terms      = {sorted(required - set(coef))}")
    print(f"  spurious terms     = {sorted(spurious)}")
    ok = (all(e < 0.05 for e in errors.values())
          and not (required - set(coef))
          and all(abs(v) < 0.05 for v in spurious.values()))
    print(f"  verdict: {'RECOVERED' if ok else 'PARTIAL/AMBIGUOUS'}")

    out = Path("experiments/results") / f"pde_{args.pde}"
    out.mkdir(parents=True, exist_ok=True)
    (out / "pde_report.txt").write_text(
        f"discovered: u_t = {d.expression}\n"
        f"truth:      {truth_str}\n"
        f"residual:   {d.residual}\nterms: {d.terms}\n"
        f"coefficient errors: {errors}\nspurious: {spurious}\n",
        encoding="utf-8")
    print(f"\nReport -> {out / 'pde_report.txt'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
