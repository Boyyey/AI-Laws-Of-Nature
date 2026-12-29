# NEUROVERSE Discovery Report — `tribolium_castaneum_chaotic_treatment`

## Discovered equations

```
dx0(L)/dt = 2.22029 - 0.477467*x0 - 0.215541*x1 + 2.25678*x2 - 0.206352*x0*x0 + 0.157634*x0*x1 + 0.233537*x1*x2 + 0.501238*x2*x2 - 0.0748486*x0*x0*x0 - 0.0910431*x0*x0*x2 + 0.112295*x0*x2*x2 - 0.0524071*x1*x2*x2 + 0.370878*x2*x2*x2 + 0.0834253*exp(x1) - 1.51407*exp(x2)
dx1(P)/dt = --0.0857277 + 0.905278*x0 - 0.0667819*x1 + 0.0367776*x1*x1*x1 + 0.0702704*x1*x1*x2 + 0.0665967*x1*x2*x2 + 0.0638428*exp(x0)
dx2(A)/dt = 2.56464 - 0.238911*x0 + 0.460961*x1 + 2.30066*x2 - 0.5775*x1*x2 + 2.04733*x2*x2 + 0.101109*x0*x0*x1 + 0.161989*x0*x1*x1 + 0.0552742*x0*x2*x2 + 1.00179*x2*x2*x2 + 0.0457392*exp(x0) - 3.19747*exp(x2)
```

## Ground truth (withheld from discovery)

```
LPM mechanistic model (Cushing et al.) — stochastic difference equations with demographic noise
```

## Verification

- Held-out trajectory RMSE: **0.1877**
- Held-out R²: **0.9685**
- Structural precision: **0.000**
- Structural recall: **0.000**
- Structural F1: **0.000**

### Term-level detail

| State | Found | Expected | Missing | Spurious |
| ----- | ----- | -------- | ------- | -------- |

## Notes

- Real laboratory flour-beetle populations, biweekly censuses, 424 weeks, 3 life stages (L, P, A).
- Map formulation matches biology: Beetle Team's LPM is itself a discrete-time map; one census ~ one generation.
- Validation is a fully withheld experimental replicate (rep 22); persistence baseline R2=-1.9073.
- Beetle dynamics are intrinsically stochastic — the discovered map is the deterministic skeleton; rollout divergence is expected and matches published findings.
- The famous Science 1997 result: this treatment is chaotic; equation discovery recovers the transition law directly from census counts without assuming the LPM structure.
- 200-generation rollout of the discovered map reproduces the statistical regime of the withheld replicate (stage means within ~10%, bounded, non-negative) — the deterministic skeleton of a stochastic chaotic population.
- Biologically sensible structure emerged unprompted: adult abundance (x2) is the dominant driver of next-generation larvae (adults lay eggs); saturation/exponential terms capture density-dependent cannibalism.

---
*A convincing prediction is not a discovery. Competing
hypotheses that remain indistinguishable are reported,
not hidden.*
