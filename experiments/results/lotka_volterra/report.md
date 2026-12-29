# NEUROVERSE Discovery Report — `lotka_volterra`

## Discovered equations

```
dprey/dt = 1.49921*x0 - 0.799754*x0*x1
dpredator/dt = -1.19864*x1 + 0.599536*x0*x1
```

## Ground truth (withheld from discovery)

```
dx/dt = 1.5*x - 0.8*x*y
dy/dt = 0.6*x*y - 1.2*y
```

## Verification

- Held-out trajectory RMSE: **0.02969**
- Held-out R²: **0.9996**
- Structural precision: **1.000**
- Structural recall: **1.000**
- Structural F1: **1.000**

### Term-level detail

| State | Found | Expected | Missing | Spurious |
| ----- | ----- | -------- | ------- | -------- |
| prey | x0, x0*x1 | x0, x0*x1 | — | — |
| predator | x0*x1, x1 | x0*x1, x1 | — | — |

## Coefficient stability (bootstrap)

| Term | mean | std | n |
| ---- | ---- | --- | - |
| predator::x0*x1 | 0.5995 | 0.0006484 | 10 |
| predator::x1 | -1.199 | 0.001139 | 10 |
| prey::x0 | 1.5 | 0.001383 | 10 |
| prey::x0*x1 | -0.7998 | 0.0006562 | 10 |

## Evolutionary symbolic regression

```
((-0.7998*(x0*x1))+(1.499*x0))
((0.5995*((1*x0)*x1))+(-1.199*x1))
```

---
*A convincing prediction is not a discovery. Competing
hypotheses that remain indistinguishable are reported,
not hidden.*
