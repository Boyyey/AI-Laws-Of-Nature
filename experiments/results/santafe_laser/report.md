# NEUROVERSE Discovery Report — `santafe_laser_delay_embedding`

## Discovered equations

```
dz0/dt = 0.839363*x0 + 0.0802509*x1 - 0.867183*x2 + 0.748658*x0*x1 - 0.65775*x1*x2 + 0.0518692*x2*x2
dz1/dt = -0.916706*x0 + 0.911049*x2 - 0.812531*x0*x1 + 0.797803*x1*x2
dz2/dt = 0.954198*x0 - 0.0680215*x1 - 0.91904*x2 + 0.869708*x0*x1 + 0.0215965*x1*x1 - 0.878347*x1*x2 - 0.0281356*x2*x2
```

## Ground truth (withheld from discovery)

```
UNKNOWN — real physical system; delay-embedded effective model only
```

## Verification

- Held-out trajectory RMSE: **0.8568**
- Held-out R²: **-0.3500**
- Structural precision: **0.000**
- Structural recall: **0.000**
- Structural F1: **0.000**

### Term-level detail

| State | Found | Expected | Missing | Spurious |
| ----- | ----- | -------- | ------- | -------- |

## Discovered map  x[n+1] = F(x[n])

One-step held-out R²: **0.9537**

```
z0[n+1] = 0.137426*x0 - 1.17182*x1 - 0.484022*x2 - 0.441136*x0*x0 - 0.877815*x0*x1 - 0.261716*x0*x2 + 0.0824158*x1*x1
z1[n+1] = 0.779445*x0 + 1.05351*x1 - 0.342069*x2 + 0.906367*x0*x1 - 0.330127*x0*x2 - 0.0939967*x1*x2 - 0.0402077*x2*x2
z2[n+1] = -0.333084*x0 + 1.06004*x1 + 0.780958*x2 - 0.0416036*x0*x0 - 0.0851697*x0*x1 - 0.331284*x0*x2 + 0.910554*x1*x2
```

## Notes

- Real far-infrared laser intensity (U. Huebner, PTB Braunschweig; N.B. Abraham & C.O. Weiss). Chaotic regime, SNR ~300.
- State reconstructed by Taken delay embedding — coordinates are a nonlinear reparametrization, so results are EFFECTIVE models, not the microscopic laser equations (Maxwell-Bloch type).
- ODE discovery (smooth flow): held-out R2=-0.350 — poor; sampled chaotic data is better modeled as a map.
- MAP discovery: tau=2, one-step test R2=0.9537; rollout predictable for ~3 steps (chaos horizon).
- Competing effective models at other embedding dims/delays/libraries are expected to fit comparably — honest ambiguity.

---
*A convincing prediction is not a discovery. Competing
hypotheses that remain indistinguishable are reported,
not hidden.*
