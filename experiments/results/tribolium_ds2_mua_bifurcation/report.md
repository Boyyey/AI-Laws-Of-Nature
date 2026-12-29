# NEUROVERSE Discovery Report — `tribolium_ds2_mua_bifurcation`

## Discovered equations

```
dL(log)/dt = 0.454668 - 0.434399*x0 - 0.431302*x2 - 0.155651*x0*x0 - 0.116217*x0*x2 - 0.0810901*x0*x3 - 0.184*x1*x2 - 0.116529*x1*x3 - 0.195807*x2*x2 - 0.0762578*x2*x3 - 0.125217*x3*x3 - 0.345493*exp(x0) + 0.265035*exp(x2) + 0.0592864*exp(x3)
dP(log)/dt = --0.80565 - 0.206661*x1 - 0.0727701*x3 - 0.198837*x0*x0 - 0.189389*x1*x1 + 0.0957341*x1*x2 + 0.060072*x3*x3 + 0.731834*exp(x0) + 0.218714*exp(x1) - 0.188903*exp(x2)
dA(log)/dt = --0.126984 + 0.263858*x0 + 0.618674*x1 + 0.709248*x2 - 0.0956701*x3 - 0.295383*x0*x1 - 0.182574*x1*x2 + 0.30146*x1*x3 + 0.104871*x2*x2 - 0.114263*exp(x0) + 0.0766825*exp(x2) - 0.132694*exp(x3)
dmua/dt = 0.998747*x3
```

## Ground truth (withheld from discovery)

```
LPM mechanistic model with mua as bifurcation parameter
```

## Verification

- Held-out trajectory RMSE: **nan**
- Held-out R²: **0.6258**
- Structural precision: **0.000**
- Structural recall: **0.000**
- Structural F1: **0.000**

### Term-level detail

| State | Found | Expected | Missing | Spurious |
| ----- | ----- | -------- | ------- | -------- |

## Notes

- Second bifurcation axis: adult mortality mua instead of cannibalism cpa. If the engine learns parameter dependence correctly, LOTO should again succeed in the interior of the gradient.
- LOTO R2 per treatment: mua=0.04:0.554, mua=0.27:0.750, mua=0.5:0.727, mua=0.73:0.716, mua=0.96:0.381
- Control treatment (trt 1) excluded: mua unmanipulated/unestimated.
- Series are shorter (40 weeks) than DS3/DS6 — noisier estimates expected; interpret R2 accordingly.

---
*A convincing prediction is not a discovery. Competing
hypotheses that remain indistinguishable are reported,
not hidden.*
