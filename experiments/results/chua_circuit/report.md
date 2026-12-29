# NEUROVERSE Discovery Report — `chua_circuit_delay_embedding`

## Discovered equations

```
dx0/dt = -0.206037*x1 - 0.110535*x2
dx1/dt = 0.193267*x0 - 0.193744*x2
dx2/dt = 0.110431*x0 + 0.205553*x1
```

## Ground truth (withheld from discovery)

```
Chua equations with piecewise-linear diode i_d(x)=m0*x+(m1-m0)(|x+Bp|-|x-Bp|); only voltage channel recorded -> delay embedding is a reparametrization
```

## Verification

- Held-out trajectory RMSE: **1.751**
- Held-out R²: **-0.9139**
- Structural precision: **0.000**
- Structural recall: **0.000**
- Structural F1: **0.000**

### Term-level detail

| State | Found | Expected | Missing | Spurious |
| ----- | ----- | -------- | ------- | -------- |

## Discovered map  x[n+1] = F(x[n])

One-step held-out R²: **0.9859**

```
x0[n+1] = 0.934937*x0 - 1.05274*x1 + 1.32571*x2 - 0.813341*x3 + 0.324996*x4 - 0.104742*x6 + 0.078644*x0*x0*x0 - 0.122783*x0*x0*x2 + 0.0699608*x0*x0*x3 - 0.165495*x0*x0*x4 + 0.0460486*x0*x0*x5 - 0.0551056*x0*x0*x6 + 0.0503568*x0*x1*x2 + 0.0434198*x0*x1*x3 + 0.114153*x0*x1*x4 + 0.0809618*x0*x2*x2 + 0.0714188*x0*x2*x5 + 0.0545133*x0*x7*x7 - 0.0464903*x1*x1*x1 + 0.0624656*x1*x2*x4 - 0.0899219*x1*x2*x5 - 0.0660227*x1*x3*x3 - 0.0551927*x1*x3*x6 + 0.0451269*x1*x4*x6 - 0.0411609*x1*x7*x7 + 0.0351293*x2*x3*x7 + 0.0535023*x2*x5*x6 - 0.0407901*x2*x5*x7 - 0.0286414*x3*x5*x5 - 0.0296954*x3*x7*x7 + 0.0488219*x4*x5*x7
x1[n+1] = 1*x0
x2[n+1] = 1*x1
x3[n+1] = 1*x2
x4[n+1] = 1*x3
x5[n+1] = 1*x4
x6[n+1] = 1*x5
x7[n+1] = 1*x6
```

## Notes

- Real experimental Chua circuit, single voltage channel, 100k samples at 10 kHz. Regime switching visible in window statistics (std alternates ~1.3 / ~2.7).
- Delay-embedded state is a nonlinear reparametrization of (v_C1, v_C2, i_L); discovered equations are EFFECTIVE, not the microscopic Chua law.
- Chua's diode nonlinearity is piecewise-linear; the polynomial library approximates it — coefficients absorb the kinks.
- ODE (smooth-flow) discovery: held-out R2=-0.914.
- MAP discovery: dim=8, tau=1, one-step test R2=0.9859; rollout predictable ~13 steps.
- The discovered map is dominated by shift-register structure (z[n+1] components equal past z[n] components); only the newest-sample equation carries dynamics — a nonlinear AR recurrence of order ~dim-1, consistent with Takens embedding theory.

---
*A convincing prediction is not a discovery. Competing
hypotheses that remain indistinguishable are reported,
not hidden.*
