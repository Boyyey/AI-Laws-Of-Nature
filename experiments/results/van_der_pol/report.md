# NEUROVERSE Discovery Report — `van_der_pol`

## Discovered equations

```
dx/dt = 0.999835*x1
dv/dt = -0.998613*x0 + 1.49035*x1 - 1.48834*x0*x0*x1
```

## Ground truth (withheld from discovery)

```
dx/dt = v
dv/dt = 1.5*v - 1.5*x^2*v - x
```

## Verification

- Held-out trajectory RMSE: **0.01041**
- Held-out R²: **0.9999**
- Structural precision: **1.000**
- Structural recall: **1.000**
- Structural F1: **1.000**

### Term-level detail

| State | Found | Expected | Missing | Spurious |
| ----- | ----- | -------- | ------- | -------- |
| x | x1 | x1 | — | — |
| v | x0, x0*x0*x1, x1 | x0, x0*x0*x1, x1 | — | — |

## Coefficient stability (bootstrap)

| Term | mean | std | n |
| ---- | ---- | --- | - |
| v::x0 | -0.9982 | 0.0004937 | 10 |
| v::x0*x0*x1 | -1.489 | 0.001355 | 10 |
| v::x1 | 1.491 | 0.002662 | 10 |
| x::x1 | 0.9999 | 0.0004364 | 10 |

## Evolutionary symbolic regression

```
x1
((((-1.002*(1*x0))+(0.22*((1*x0)*x1)))+(-0.05513*((1*x1)*x1)))+(0.01846*((1*x0)*x0)))
```

---
*A convincing prediction is not a discovery. Competing
hypotheses that remain indistinguishable are reported,
not hidden.*
