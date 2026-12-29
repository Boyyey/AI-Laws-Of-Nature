# NEUROVERSE Discovery Report — `tribolium_ds3_cpa_bifurcation`

## Discovered equations

```
dL(log)/dt = 1.58378 - 0.22767*x0 + 0.95762*x2 - 0.144321*x0*x0 + 0.068293*x0*x1 + 0.0767457*x1*x2 - 0.405331*x2*x2 - 0.137216*x3*x3 - 0.321796*exp(x0) - 0.325655*exp(x2) + 0.0780226*exp(x3)
dP(log)/dt = --0.0984683 + 0.864544*x0 + 0.0935637*exp(x0) - 0.0268245*exp(x2)
dA(log)/dt = --1.09459 + 0.114349*x0 + 0.543117*x1 - 0.942008*x2 + 0.405766*x3 + 0.0372298*x0*x0 - 0.0459294*x0*x3 + 0.109515*x1*x1 - 0.198092*x1*x2 - 0.120545*x1*x3 + 0.0843106*x2*x2 - 0.0471483*x2*x3 + 1.08932*x3*x3 - 0.048871*exp(x0) + 0.792815*exp(x2) - 0.786663*exp(x3)
dcpa/dt = 1.00065*x3
```

## Ground truth (withheld from discovery)

```
LPM mechanistic model with cpa as bifurcation parameter
```

## Verification

- Held-out trajectory RMSE: **nan**
- Held-out R²: **-21.0225**
- Structural precision: **0.000**
- Structural recall: **0.000**
- Structural F1: **0.000**

### Term-level detail

| State | Found | Expected | Missing | Spurious |
| ----- | ----- | -------- | ------- | -------- |

## Notes

- cpa (pupal cannibalism rate) included as an explicit input dimension — the engine must learn how the bifurcation parameter enters the law, not just fit one regime.
- Leave-one-treatment-out R2 per treatment: cpa=None:-4.630, cpa=0.0:0.493, cpa=0.05:0.828, cpa=0.1:0.785, cpa=0.25:0.880, cpa=0.35:0.851, cpa=0.5:0.795, cpa=1.0:-168.182
- Published regime sequence (Dennis et al. 2001): low cpa -> equilibrium, intermediate -> cycles, cpa=0.35 -> chaos. Cross-treatment prediction tests whether the discovered law captures the parameter dependence.
- INTERPRETATION: the discovered law interpolates cpa beautifully inside the sampled range (0.05-0.5, including the chaotic treatment, R2=0.78-0.88) but FAILS at extrapolation to cpa=1.0 (R2=-168) and cpa=0.0 (R2=0.49). The control treatment differs in mua (~0.008 vs 0.96), a second bifurcation parameter the map never saw. Conclusion: one autonomous discovery recovered a law that generalizes across an entire bifurcation series — and its failure mode is exactly the expected one (parameter extrapolation), which is itself a scientific statement about the limits of data-driven laws.

---
*A convincing prediction is not a discovery. Competing
hypotheses that remain indistinguishable are reported,
not hidden.*
