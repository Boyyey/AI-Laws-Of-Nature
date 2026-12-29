# NEUROVERSE Discovery Report — `harmonic_oscillator`

## Discovered equations

```
dx/dt = 0.987149*x1
dv/dt = -1.96911*x0
```

## Ground truth (withheld from discovery)

```
dx/dt = v
dv/dt = -2*x
```

## Verification

- Held-out trajectory RMSE: **0.2582**
- Held-out R²: **0.9469**
- Structural precision: **1.000**
- Structural recall: **1.000**
- Structural F1: **1.000**

### Term-level detail

| State | Found | Expected | Missing | Spurious |
| ----- | ----- | -------- | ------- | -------- |
| x | x1 | x1 | — | — |
| v | x0 | x0 | — | — |

## Coefficient stability (bootstrap)

| Term | mean | std | n |
| ---- | ---- | --- | - |
| v::x0 | -1.97 | 0.008252 | 10 |
| x::x1 | 0.9887 | 0.002728 | 10 |

## Evolutionary symbolic regression

```
((0.9876*x1)+(-0.03156*((1*x0)*x1)))
((-0.03936*(x0*x1))+(-1.971*x0))
```

---
*A convincing prediction is not a discovery. Competing
hypotheses that remain indistinguishable are reported,
not hidden.*
