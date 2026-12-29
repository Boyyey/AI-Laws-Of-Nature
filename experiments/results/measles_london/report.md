# NEUROVERSE Discovery Report — `london_measles_1944_1964`

## Discovered equations

```
dI_t/dt = 1.2497*x0 - 0.199508*x1 - 0.434265*x0*x4 + 0.47342*x1*x4 - 0.0630987*exp(x1) + 0.119761*exp(x4)
dI_t-1/dt = 1*x0
dI_t-2/dt = 1*x1
dsin(phase)/dt = 0.970942*x3 + 0.239316*x4
dcos(phase)/dt = -0.239316*x3 + 0.970942*x4
```

## Ground truth (withheld from discovery)

```
Earn et al. 2001 seasonally-forced SIR (Nature 410:303) — the contested model class
```

## Verification

- Held-out trajectory RMSE: **nan**
- Held-out R²: **0.9631**
- Structural precision: **0.000**
- Structural recall: **0.000**
- Structural F1: **0.000**

### Term-level detail

| State | Found | Expected | Missing | Spurious |
| ----- | ----- | -------- | ------- | -------- |

## Notes

- CONTESTED QUESTION: chaotic childhood epidemics vs seasonally-forced SIR (Earn et al. 2001).
- Map with seasonal input: held-out one-step R2=0.9631.
- Ablation (no season): R2=0.9582 vs persistence 0.944 — season adds real but modest signal; most predictability is intrinsic short-term structure.
- Discovered dynamic eq interacts incidence with cos(phase): transmission modulation by season — qualitatively the Earn et al. forced-SIR mechanism, found without assuming it.
- 104-step (2-year) rollout correlation ~0.4: the law captures multi-annual wave structure but degrades — consistent with the literature's finding that low-dimensional models explain qualitative, not detailed, long-term dynamics.
- Effective model in delay-embedding space; S,I,R compartments unobserved. Consistency with forced-SIR skeleton vs high-dimensional chaos is the scientific question.

---
*A convincing prediction is not a discovery. Competing
hypotheses that remain indistinguishable are reported,
not hidden.*
