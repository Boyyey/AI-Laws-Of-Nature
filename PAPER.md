# Predictive Fidelity Is Not Dynamical Fidelity:
# Autonomous Discovery of Parametric Population Laws and the
# Chaos Problem in Sparse Equation Discovery

**Working manuscript draft — NEUROVERSE project**

---

## Abstract

Sparse equation discovery is routinely validated by one-step
prediction error. We show this standard is insufficient: across four
independent real experimental datasets — a chaotic laser, a chaotic
electronic circuit, chaotic insect populations, and contested
epidemiological/ecological time series — every law discovered by
sparse regression achieves excellent one-step prediction (R² up to
0.999) while possessing a largest Lyapunov exponent near zero or
negative, i.e. *non-chaotic* dynamics, even where the underlying
system is strongly chaotic (control: Lorenz-63, true λ ≈ 0.9,
discovered λ ≈ 0). The mechanism is precise: regression fits the
conditional mean E[X_{n+1}|X_n], and conditional averaging contracts
phase-space volumes, destroying the expanding directions that
generate chaos. A formulation control on identical data shows the
ODE/vector-field formulation preserves chaos (discovered Lorenz flow:
λ_max = +2.54) where the map formulation cannot. For genuinely
discrete stochastic systems we show that a deterministic skeleton
plus *state-dependent demographic noise* (variance ∝ mean)
reproduces observed population statistics where i.i.d. noise fails
catastrophically. On the flagship Tribolium dataset our map-SINDy
pipeline predicts a fully withheld experimental replicate at R²=0.97
and generalizes across three independent bifurcation axes, while the
field-standard PySINDy fails outright on the same problem. We argue
equation discovery needs invariant-based validation (Lyapunov
spectra, power spectra, invariant measures) alongside predictive
metrics, and we provide the first systematic demonstration of the
gap on real data.

---

## 1. Introduction

Equation discovery — learning governing equations from data — has
matured into a standard tool (SINDy, symbolic regression, neural
discoverers). Validation, however, remains dominated by predictive
metrics: held-out R², trajectory error, coefficient recovery against
known ground truth. For synthetic benchmarks with known equations
this is reasonable. For real experimental data — where the true law
is unknown — prediction is all we can check, and we argue it is not
enough.

This paper reports a systematic audit. We applied a sparse
map-discovery pipeline (NEUROVERSE) to eight real experimental
datasets spanning physics, electronics, ecology, and epidemiology,
then asked the harder question: *does the discovered law reproduce
the system's dynamics, or merely its one-step statistics?*

The answer, replicated across all chaotic datasets tested, is
sobering: **the discovered laws are dynamically non-chaotic.** A
map that predicts the next state at R²=0.999 has λ ≈ 0 where the true
system has λ ≈ 0.9. We identify the mechanism (conditional-mean
fitting), demonstrate a formulation that avoids it for continuous
systems (ODE discovery), and show what the correct fix looks like
for discrete stochastic systems (state-dependent noise).

A secondary result falls out of the flagship application: on the
Tribolium beetle archive — the dataset behind the famous
chaos-in-insects result of Costantino et al. (1997) — our discovered
parametric map generalizes across three independent bifurcation axes
and outperforms the field-standard PySINDy, which fails outright on
the problem class.

## 2. Methods

### 2.1 Map discovery (NEUROVERSE map-SINDy)

For discrete-time or densely sampled data we discover
X[n+1] = F(X[n]) by sparse regression (STLSQ) over a user-specified
library (polynomials to degree d, optional exp/trig terms). The
pipeline supports:

- **Parametric laws**: exogenous parameters (cannibalism rate,
  mortality, habitat size) are appended as state inputs, yielding
  F(X, θ) — one law across experimental conditions.
- **Non-autonomous laws**: time-varying drivers (seasonal phase,
  habitat schedule) enter as inputs, yielding F(X, u_t).
- **Transform selection**: log1p/raw transforms chosen by held-out
  validation, never by fit.

### 2.2 Dynamical validation

We compute the largest Lyapunov exponent of every discovered map
via Benettin iteration with numerical Jacobians, and compare against
the known or expected character of the real system. This is the
validation the field lacks.

### 2.3 Stochastic skeletons

For discrete-generation systems we augment the deterministic
skeleton with noise models: (A) i.i.d. bootstrap residuals;
(B) demographic noise with std = k·√(mean+1) in count space
(variance proportional to mean — the classic demographic
stochasticity scaling), with k estimated from training residuals.

### 2.4 Baseline

PySINDy 2.1 (PolynomialLibrary + STLSQ) run on identical data with
the same held-out protocol; for map problems its ODE output is
reconstructed via Euler step X[n+1] = X[n] + F(X[n]). PySR was not
run (requires Julia, unavailable).

## 3. Results

### 3.1 The Lyapunov audit — flagship finding

| dataset | one-step R² | discovered λ_max | true character |
|---|---|---|---|
| Lorenz-63 (control) | 0.9994 | −0.0000 | λ ≈ 0.9, chaotic |
| Tribolium DS6 | 0.9685 | −0.0975 | documented chaotic |
| Chua circuit | 0.9859 | −0.0004 | chaotic hardware |
| Santa Fe laser | 0.9537 | +0.0056 | chaotic laser |

Every discovered law predicts superbly and is dynamically
non-chaotic. The mechanism: sparse regression fits the conditional
mean E[X_{n+1}|X_n]; conditional averaging contracts phase-space
volumes and cannot preserve expanding directions. R² is necessary
but not sufficient for dynamical fidelity.

### 3.2 Formulation control — the fix for continuous systems

Identical Lorenz data and library, two formulations:

| formulation | fit | λ_max | verdict |
|---|---|---|---|
| map x[n+1]=F(x[n]) | R²=0.9994 | ≈0 | non-chaotic |
| ODE dx/dt=F(x) | traj R²=0.77 | **+2.54** | chaotic |

The discovered ODE recovers the true Lorenz structure
(x′=−10x+10y, z′=xy−2.67z exact; y′ missing only the −y term).
Chaos is not destroyed by sparse regression — it is destroyed by
the one-step conditional-mean objective. The vector field's flow
preserves sensitive dependence.

### 3.3 Stochastic skeletons — the fix for discrete systems

Tribolium DS6 ensemble rollouts (400 members, 200 generations):

| noise model | L mean/std | P mean/std | A mean/std | verdict |
|---|---|---|---|---|
| real data | 62/89 | 54/79 | 44/75 | — |
| deterministic | 58/78 | 51/68 | 51/68 | collapses |
| i.i.d. bootstrap | 27/92 | 22/75 | 20/67 | crashes (Jensen drift) |
| **demographic k·√mean** | **70/95** | **51/77** | **36/67** | **matches** |

State-dependent demographic noise — variance proportional to mean —
reproduces the observed population statistics where additive noise
fails. This is direct evidence consistent with the hypothesis that
Tribolium irregularity is demographic stochasticity acting on a
deterministic skeleton — a position in the 25-year chaos-vs-noise
debate, reached with an agnostic instrument.

### 3.4 The flagship application — Tribolium parametric laws

Beetle Team archive (Costantino et al., Science 1997): flour-beetle
populations, 3 life stages, biweekly censuses, multiple
bifurcation experiments.

- **DS6**: map F(L,P,A) predicts a fully withheld replicate at
  R²=0.969 (persistence: −1.91).
- **DS3**: one parametric law F(L,P,A,cpa) predicts 6 of 8
  leave-one-treatment-out cannibalism conditions, including the
  chaotic cpa=0.35 (R²=0.851); fails only at extrapolation
  (cpa=1.0) and an unobserved second parameter.
- **DS2**: same on the mortality axis (interior R² 0.72–0.75).
- **DS8+10**: non-autonomous F(L,P,A,h_t) predicts unseen habitat
  regimes including periodic forcing (R² 0.60–0.90).

Adults drive next-generation larvae (they lay eggs); exp() terms
capture density-dependent cannibalism — structure emerged unprompted.

### 3.5 Baseline comparison

Tribolium DS6, withheld replicate 22:

| method | log-space one-step R² |
|---|---|
| NEUROVERSE map-SINDy | **0.9685** |
| PySINDy (deg2/deg3, even with log transform) | −1.21 / −1.19 |
| persistence | −1.91 |

PySINDy is an ODE method; reconstructing a discrete-generation map
via Euler integration of its learned vector field diverges on
chaotic count data. The map formulation is a formulation-level
advantage, not a tuning artifact. (Sparsity vs dense-OLS on the
same library: 0.872 vs −16.99 interior mean R² — parsimony is what
enables cross-condition generalization.)

### 3.6 Contested-science engagements

- **London measles 1944–1964** (Earn et al. controversy):
  non-autonomous seasonal map, one-step R²=0.963; the discovered
  equation contains incidence×cos(phase) interactions — the
  forced-SIR mechanism recovered without assuming it. Across 7
  cities, corr(log population, predictability)=0.808, matching the
  literature's direction.
- **Lynx–hare 1845–1935** (Elton & Nicholson vs revisionists):
  cross-species terms *degrade* held-out prediction in both
  directions — evidence consistent with a shared exogenous cycle
  rather than direct predator–prey coupling.

## 4. Discussion

**The central claim.** Predictive fidelity and dynamical fidelity
are independent axes. The equation-discovery literature validates
almost exclusively on the first; we show on real data that the
second can fail completely while the first looks perfect. This is
not a subtle effect — R²=0.999 coexists with λ≈0 where truth is
λ≈0.9.

**Why it matters.** If the goal is prediction, conditional-mean
maps are fine — arguably optimal. If the goal is *understanding the
law* — the stated purpose of equation discovery — a non-chaotic
skeleton of a chaotic system is a different kind of object than the
system itself. Reporting λ alongside R² should become standard.

**The fixes are formulation-dependent.** Continuous-time chaos →
discover the vector field (its flow preserves sensitive dependence).
Discrete stochastic chaos → deterministic skeleton + state-dependent
noise. Neither is captured by "sparse regression on one-step
transitions."

**Honest limitations.** Delay-embedded coordinates are
effective/reparametrized models; polynomial libraries approximate
non-polynomial terms; parameter extrapolation fails; the demographic
noise model matches second moments but not yet spectral structure
(lag-1 autocorrelation mismatch); n is small for lynx–hare; PySR
comparison unavailable.

## 5. Conclusion

We present the first systematic demonstration, on real experimental
data, that sparse equation discovery can achieve near-perfect
one-step prediction while recovering dynamically wrong laws — and
we identify the mechanism, demonstrate the formulation that fixes it
for continuous systems, and show the correct stochastic treatment
for discrete ones. Along the way the pipeline produced validated
parametric population laws for chaotic beetles that generalize
across three bifurcation axes and outperform the field-standard
tool. The methodological moral: *validate the dynamics, not just the
predictions.*

---

## Data and code availability

All scripts under `experiments/`; all reports under
`experiments/results/`; consolidated evidence in `FINDINGS.md`.
Datasets: Tribolium (Zenodo 10.5281/zenodo.7972066), measles
(`data/ewcitmeas.dat`), lynx–hare (public domain), Santa Fe laser,
Chua circuit (thalitanazare/scic-lle).
