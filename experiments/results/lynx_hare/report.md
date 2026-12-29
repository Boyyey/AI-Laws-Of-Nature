# NEUROVERSE Discovery Report — `hudson_bay_lynx_hare_1845_1935`

## Discovered equations

```
dhare(log pelt thousands)/dt = {'hare': (np.float64(0.48922655438622975), np.float64(0.33283007397671927), np.float64(0.12992382200700958)), 'lynx': (np.float64(0.8325081516506915), np.float64(0.79795757710612), np.float64(0.3144701486427366))}
```

## Ground truth (withheld from discovery)

```
Elton & Nicholson 1942 predator-prey hypothesis vs revisionist common-driver view — contested
```

## Verification

- Held-out trajectory RMSE: **nan**
- Held-out R²: **0.6609**
- Structural precision: **0.000**
- Structural recall: **0.000**
- Structural F1: **0.000**

### Term-level detail

| State | Found | Expected | Missing | Spurious |
| ----- | ----- | -------- | ------- | -------- |

## Notes

- CENTURY-OLD CONTROVERSY: is the 10-year cycle predator-prey or common-cause?
- hare[t+1]: own-lag R2=0.489, +lynx R2=0.333, lynx-only R2=0.130
- lynx[t+1]: own-lag R2=0.833, +hare R2=0.798, hare-only R2=0.314
- Cross-species terms fail to improve out-of-sample prediction in BOTH directions — evidence consistent with a shared exogenous cycle (food web) rather than direct coupling. Suggestive, not conclusive: n=91, pelts are noisy proxies.

---
*A convincing prediction is not a discovery. Competing
hypotheses that remain indistinguishable are reported,
not hidden.*
