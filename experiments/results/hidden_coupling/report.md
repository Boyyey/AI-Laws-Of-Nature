# NEUROVERSE Discovery Report — `hidden_coupling`

## Discovered equations

```
dx/dt = 0.999693*x0 - 0.499407*x0*x1 + 0.297143*x2*x2
dy/dt = -0.800044*x1 + 0.399973*x0*x1
dz/dt = 0.199934*x0 - 0.499691*x2
```

## Ground truth (withheld from discovery)

```
dx/dt = 1*x - 0.5*x*y + 0.3*z^2
dy/dt = 0.4*x*y - 0.8*y
dz/dt = 0.2*x - 0.5*z
```

## Verification

- Held-out trajectory RMSE: **0.01127**
- Held-out R²: **0.9999**
- Structural precision: **1.000**
- Structural recall: **1.000**
- Structural F1: **1.000**

### Term-level detail

| State | Found | Expected | Missing | Spurious |
| ----- | ----- | -------- | ------- | -------- |
| x | x0, x0*x1, x2*x2 | x0, x0*x1, x2*x2 | — | — |
| y | x0*x1, x1 | x0*x1, x1 | — | — |
| z | x0, x2 | x0, x2 | — | — |

## Coefficient stability (bootstrap)

| Term | mean | std | n |
| ---- | ---- | --- | - |
| x::x0 | 0.9996 | 0.000799 | 10 |
| x::x0*x1 | -0.4992 | 0.000303 | 10 |
| x::x2*x2 | 0.296 | 0.002326 | 10 |
| y::x0*x1 | 0.4001 | 0.0001985 | 10 |
| y::x1 | -0.8003 | 0.0004699 | 10 |
| z::1 | 0.01528 | 0.03347 | 3 |
| z::x0 | 0.2061 | 0.01075 | 10 |
| z::x0*x0 | -0.003154 | 0.0002114 | 2 |
| z::x0*x1 | -0.002757 | 0.00624 | 4 |
| z::x0*x2 | -0.005034 | 0.02833 | 6 |
| z::x1 | 0.01541 | 0.03312 | 4 |
| z::x1*x1 | -0.001734 | 0.008078 | 4 |
| z::x1*x2 | -0.007223 | 0.07293 | 6 |
| z::x2 | -0.5471 | 0.1268 | 10 |
| z::x2*x2 | 0.09648 | 0.2207 | 5 |

## Evolutionary symbolic regression

```
(((-0.4847*((1*x0)*x1))+(0.05582*(1*x1)))+(1.018*(1*x0)))
((-0.8*x1)+(0.4*(x0*x1)))
((((0.1184*((1*x0)*x2))+(0.0511*(1*x0)))+(-0.2786*((1*x2)*x2)))+(-0.04978*(1*x1)))
```

## Proposed experiments (active learning)

- Initialize system at x0=[-0.6255, 5.4112, 0.8726] and observe for t in (0.0, 20.0); models diverge by 6.02e+05 on average. (competing model: 1.01058*x0 - 0.462241*x0*x1; -0.800044*x1 + 0.399973*x0*x1; 0.199934*x0 - 0.499691*x2)

---
*A convincing prediction is not a discovery. Competing
hypotheses that remain indistinguishable are reported,
not hidden.*
