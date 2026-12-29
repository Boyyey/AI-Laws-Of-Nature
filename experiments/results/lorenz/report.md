# NEUROVERSE Discovery Report — `lorenz`

## Discovered equations

```
dx/dt = -9.97125*x0 + 9.97151*x1
dy/dt = 6.26802 + 10.7873*x1 - 6.53719*x2 - 0.984384*x0*x0 + 0.35178*x0*x1 - 0.324738*x0*x2 + 0.220092*x1*x1 - 0.262658*x1*x2 + 0.215582*x2*x2
dz/dt = -7.99757*x0 + 3.7131*x1 - 4.10592*x2 - 0.213246*x0*x0 + 1.05483*x0*x1 + 0.198017*x0*x2 + 0.0618317*x1*x1 - 0.0909095*x1*x2 + 0.0468251*x2*x2
```

## Ground truth (withheld from discovery)

```
dx/dt = 10*(y - x)
dy/dt = x*(28 - z) - y
dz/dt = x*y - 2.667*z
```

## Verification

- Held-out trajectory RMSE: **3.09**
- Held-out R²: **0.7679**
- Structural precision: **0.481**
- Structural recall: **0.889**
- Structural F1: **0.625**

### Term-level detail

| State | Found | Expected | Missing | Spurious |
| ----- | ----- | -------- | ------- | -------- |
| x | x0, x1 | x0, x1 | — | — |
| y | 1, x0*x0, x0*x1, x0*x2, x1, x1*x1, x1*x2, x2, x2*x2 | x0, x0*x2, x1 | x0 | 1, x0*x0, x0*x1, x1*x1, x1*x2, x2, x2*x2 |
| z | x0, x0*x0, x0*x1, x0*x2, x1, x1*x1, x1*x2, x2, x2*x2 | x0*x1, x2 | — | x0, x0*x0, x0*x2, x1, x1*x1, x1*x2, x2*x2 |

## Coefficient stability (bootstrap)

| Term | mean | std | n |
| ---- | ---- | --- | - |
| x::x0 | -9.974 | 0.006507 | 10 |
| x::x1 | 9.974 | 0.006157 | 10 |
| y::1 | 6.294 | 0.4945 | 10 |
| y::x0*x0 | -0.9821 | 0.01358 | 10 |
| y::x0*x1 | 0.349 | 0.01859 | 10 |
| y::x0*x2 | -0.3248 | 0.002586 | 10 |
| y::x1 | 10.78 | 0.08378 | 10 |
| y::x1*x1 | 0.2211 | 0.008628 | 10 |
| y::x1*x2 | -0.2623 | 0.004287 | 10 |
| y::x2 | -6.534 | 0.06477 | 10 |
| y::x2*x2 | 0.2154 | 0.001984 | 10 |
| z::x0 | -8.052 | 0.8088 | 9 |
| z::x0*x0 | -0.2145 | 0.03045 | 9 |
| z::x0*x1 | 1.05 | 0.02386 | 10 |
| z::x0*x2 | 0.1995 | 0.02 | 9 |
| z::x1 | 3.748 | 0.3625 | 9 |
| z::x1*x1 | 0.06169 | 0.007075 | 9 |
| z::x1*x2 | -0.092 | 0.008698 | 9 |
| z::x2 | -3.966 | 0.4676 | 10 |
| z::x2*x2 | 0.04701 | 0.005965 | 9 |

## Notes

- Held-out RMSE is large — the discovered model may not generalize beyond the training regime.
- Structural recovery is incomplete: some true terms were missed or spurious terms were added. Multiple equations may explain the finite data — see term detail.
- Low held-out R² suggests under-fitting or chaotic divergence (expected for chaotic systems like Lorenz beyond the predictability horizon).

---
*A convincing prediction is not a discovery. Competing
hypotheses that remain indistinguishable are reported,
not hidden.*
