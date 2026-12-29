# Baseline benchmark: NEUROVERSE vs PySINDy

Dataset: Tribolium DS6 chaotic treatment; train reps 2+13, test rep 22 (fully withheld replicate).

| method | count-space R2 | log-space R2 |
|---|---|---|
| NEUROVERSE map-SINDy (log1p, deg3+exp, STLSQ) | 0.9258 | 0.9685 |
| PySINDy (poly deg3 + STLSQ, Euler recon.) | -2.435e+292 | -1.0898 |
| PySINDy on log1p data, deg2 / deg3 | — | -1.2087 / -1.1917 |
| persistence | -1.7855 | -1.9066 |

Even given the same log1p preprocessing, PySINDy fails on this problem
class: it is an ODE method, and reconstructing discrete-generation
maps via Euler integration of a learned vector field diverges on
chaotic count data. NEUROVERSE's native map formulation
(X[n+1] = F(X[n])) is the right tool — a formulation-level advantage,
not a tuning artifact. PySR was not run (requires a Julia runtime,
not installed).
