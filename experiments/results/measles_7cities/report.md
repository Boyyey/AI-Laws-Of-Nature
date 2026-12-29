# NEUROVERSE Discovery Report — `measles_7_cities_1948_1987`

## Discovered equations

```
dI_t/dt = London
dI_t-1/dt = Bristol
dI_t-2/dt = Liverpool
dsin(wk)/dt = Manchester
dcos(wk)/dt = Newcastle
```

## Ground truth (withheld from discovery)

```
Earn et al. 2001: city size -> birth rate -> susceptible recruitment -> periodic vs chaotic regimes
```

## Verification

- Held-out trajectory RMSE: **nan**
- Held-out R²: **0.6806**
- Structural precision: **0.000**
- Structural recall: **0.000**
- Structural F1: **0.000**

### Term-level detail

| State | Found | Expected | Missing | Spurious |
| ----- | ----- | -------- | ------- | -------- |

## Notes

- Comparative law discovery: same pathogen/reporting, 30x population gradient.
- Per-city held-out R2: London=0.885, Bristol=0.666, Liverpool=0.681, Manchester=0.602, Newcastle=0.418, Birmingham=0.772, Sheffield=0.741
- corr(log10 pop, R2)=0.808 — near zero would mean city size does NOT modulate short-term predictability (one-step); regime differences may live in longer-horizon dynamics instead.

---
*A convincing prediction is not a discovery. Competing
hypotheses that remain indistinguishable are reported,
not hidden.*
