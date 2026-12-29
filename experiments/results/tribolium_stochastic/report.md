# Tribolium stochastic-skeleton test

Deterministic map = conditional-mean skeleton (lambda<0). Two noise models: (A) i.i.d. bootstrap residuals in log space; (B) demographic noise, std = k*sqrt(mean+1) in count space (variance proportional to mean).

| stage | real mean/std | det mean/std | iid-ens mean/std | demo-ens mean/std |
|---|---|---|---|---|
| L | 62.5/89.4 | 58.1/77.7 | 26.7/91.8 | 70.4/95.4 |
| P | 54.1/78.5 | 51.0/68.4 | 21.5/74.5 | 51.3/77.4 |
| A | 44.4/74.6 | 50.5/67.6 | 19.5/67.1 | 35.6/67.3 |

k coefficients: [4.367, 1.771, 1.396]
lag-1 autocorr adults: real=-0.294 det=-0.494 iid=nan demo=0.995
demo-ensemble spread ratio end/start = 1.00
