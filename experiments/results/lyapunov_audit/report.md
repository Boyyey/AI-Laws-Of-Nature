# NEUROVERSE Discovery Report — `lyapunov_audit_all_datasets`

## Discovered equations

```
dsee per-dataset reports/dt = Lorenz-63 (control): R2=0.9994, lambda=-0.0000
```

## Ground truth (withheld from discovery)

```
true dynamical character per dataset
```

## Verification

- Held-out trajectory RMSE: **nan**
- Held-out R²: **nan**
- Structural precision: **0.000**
- Structural recall: **0.000**
- Structural F1: **0.000**

### Term-level detail

| State | Found | Expected | Missing | Spurious |
| ----- | ----- | -------- | ------- | -------- |

## Notes

- FLAGSHIP FINDING: sparse map discovery achieves near-perfect one-step prediction while producing NON-CHAOTIC skeletons even for strongly chaotic systems (Lorenz control: R2=0.999 but lambda~-0.0003 vs true ~0.9).
- Mechanism: STLSQ fits the conditional mean E[X_{n+1}|X_n]; averaging contracts phase-space volumes and destroys expanding directions.
- FORMULATION CONTROL (new): on the SAME Lorenz data and library, the ODE formulation (dx/dt = F(x), Savitzky-Golay derivatives, SINDy) recovers a flow whose Lyapunov spectrum is [+2.54, -3.11, -11.98] — max exponent POSITIVE (chaotic), vs the map formulation's lambda~0. The discovered ODE is coefficient-close to the true Lorenz system (x'=-10x+10y, y'=28x-xz-y [missing -y term], z'=xy-2.67z).
- CONCLUSION: chaos is not lost by sparse regression per se — it is lost by the MAP formulation's one-step conditional-mean objective. The vector-field formulation preserves sensitive dependence because the flow, not a point predictor, generates the dynamics.
- PRACTICAL RULE: for continuous-time chaotic systems, discover the ODE vector field and validate via the flow's Lyapunov spectrum; do NOT trust a discrete map's one-step R2 as evidence of dynamical fidelity.
- Implication: predictive R2 is necessary but NOT sufficient for dynamical fidelity. Equation discovery needs invariant-based validation (Lyapunov exponents, power spectra, attractor dimension).
- Tribolium relevance: a non-chaotic discovered skeleton is consistent with the hypothesis that observed beetle irregularity is substantially demographic noise — directly relevant to the chaos-vs-noise debate. For genuinely discrete-generation systems (beetles), the chaos-preserving route is a STOCHASTIC map (learn the residual distribution), not a deterministic conditional mean.

---
*A convincing prediction is not a discovery. Competing
hypotheses that remain indistinguishable are reported,
not hidden.*
