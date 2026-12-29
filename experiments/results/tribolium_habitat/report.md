# NEUROVERSE Discovery Report — `tribolium_habitat_forcing_ds8_ds10`

## Discovered equations

```
dL(log)/dt = --0.570864 - 0.899446*x0 - 0.381231*x2 - 0.191881*x3 - 0.171473*x0*x3 - 0.0819311*x1*x3 - 0.0405962*x2*x2 - 0.0721293*x2*x3 - 0.190491*x3*x3 + 0.0678771*exp(x0) + 0.109881*exp(x2) + 0.309515*exp(x3)
dP(log)/dt = 1.14654*x0 + 0.310225*x0*x0 + 0.0561032*x1*x1 - 0.21229*exp(x0) - 0.0262114*exp(x1)
dA(log)/dt = --0.841289 - 0.51063*x1 + 0.839716*x2 + 0.155287*x3 + 0.109253*x0*x0 + 0.0592947*x0*x1 - 0.123822*x1*x1 - 0.160263*x1*x2 + 0.0937897*x1*x3 + 0.064864*x2*x2 - 0.0470913*x3*x3 + 0.589321*exp(x1) - 0.0497776*exp(x3)
dhabitat_g/dt = -0.413134*x0 - 0.538205*x1 - 0.219936*x2 - 0.609376*x3 + 0.230888*x0*x0 + 0.398905*x0*x1 + 0.250656*x0*x2 - 0.0745848*x0*x3 + 0.194661*x1*x2 + 0.0837036*x1*x3 - 0.054219*x2*x2 - 0.241819*x2*x3 - 0.0617621*x3*x3 + 0.100729*exp(x2)
```

## Ground truth (withheld from discovery)

```
LPM with habitat-size dependent carrying capacity
```

## Verification

- Held-out trajectory RMSE: **nan**
- Held-out R²: **0.7508**
- Structural precision: **0.000**
- Structural recall: **0.000**
- Structural F1: **0.000**

### Term-level detail

| State | Found | Expected | Missing | Spurious |
| ----- | ----- | -------- | ------- | -------- |

## Notes

- Non-autonomous discovery: habitat size h_t is a per-census input, so the map is F(L,P,A,h_t) — an environmental driver discovered from data, not assumed.
- LOTO R2 per habitat group: DS10_T1:0.640, DS10_T2:0.598, DS8_HS1:0.864, DS8_HS2:0.755, DS8_HS3:0.897
- DS8 alternates 28g/12g or 32g/8g; DS10 period-4 32-32-8-8 vs constant 20g — tests whether one law handles periodic forcing.

---
*A convincing prediction is not a discovery. Competing
hypotheses that remain indistinguishable are reported,
not hidden.*
