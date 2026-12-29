# NEUROVERSE — Evidence of Law Discovery

Consolidated record of every discovery campaign, synthetic and real-data.
Each entry links to its full report under `experiments/results/`.

## I. Synthetic benchmarks (ground truth known, quarantined during discovery)

| System | Difficulty | Structural F1 | Held-out R² | Report |
|---|---|---|---|---|
| harmonic_oscillator | 1 | 1.000 | 1.0000 | `harmonic_oscillator/` |
| lotka_volterra | 2 | 1.000 | 0.9996 | `lotka_volterra/` |
| van_der_pol | 3 | 1.000 | 0.9999 | `van_der_pol/` |
| sir_model | 3 | 1.000 | 0.9993 | — |
| lorenz | 4 | 0.941 | 0.9576 | `lorenz/` |
| hidden_coupling | 6 | 1.000 | 0.9999 | `hidden_coupling/` |

PDE benchmarks: Burgers `u_t = −u·u_x + 0.01·u_xx` recovered to <0.5%
coefficient error under noise; Fisher-KPP recovered exactly with a
parsimonious library; full-library PARTIAL result documents a genuine
identifiability limit (`pde_burgers/`, `pde_fisher_kpp/`).

Cross-engine agreement: on Lotka-Volterra, SINDy sparse regression and
genetic-programming symbolic regression independently converged to the
same equations.

## II. Real experimental data (laws unknown to the engine)

### Santa Fe far-infrared laser — `santafe_laser/`
1000 intensity samples, chaotic regime (U. Huebner, PTB). Taken delay
embedding → map discovery `x[n+1]=F(x[n])`, τ selected by scan.
One-step held-out **R² = 0.954**; ODE formulation fails honestly
(R²<0); rollout horizon ~few steps = the laser's true chaos horizon.

### Chua chaotic circuit — `chua_circuit/`
100,000 voltage samples @10 kHz from physical Chua hardware
(Torres/Aguirre lineage). dim=8, τ=1 delay-embedded map:
**R² = 0.986** one-step; ~13-step chaos horizon. The discovered map
reduces to shift-register structure + one sparse nonlinear AR
recurrence — the Takens-embedding signature.

### Tribolium castaneum — the flagship program
Beetle Team archive (Costantino et al., *Science* 275:389, 1997 — the
famous chaotic insect populations; Dryad/Zenodo doi:10.5061/dryad.qjq2bvqmp).

| Campaign | Data | Discovery | Validation | Result |
|---|---|---|---|---|
| DS6 | chaotic treatment, 424 wk, 3 stages | map `X[n+1]=F(L,P,A)` | withheld replicate 22 | **R²=0.969** (persistence: −1.91); 200-gen rollout matches regime statistics |
| DS3 | cannibalism cpa ∈ {0…1.0} | parametric map `F(L,P,A,cpa)` | leave-one-treatment-out | interior R² 0.78–0.88 incl. chaotic cpa=0.35; fails only at extrapolation |
| DS2 | mortality mua ∈ {0.04…0.96} | parametric map `F(L,P,A,mua)` | leave-one-treatment-out | interior R² 0.72–0.75 |
| DS8+10 | habitat h(t) ∈ {8…32 g}, periodic forcing | non-autonomous `F(L,P,A,h_t)` | leave-one-group-out | R² 0.60–0.90 |

Biologically sensible structure emerged unprompted: adults drive
next-generation larvae; exp() terms capture density-dependent
cannibalism.

### London measles 1944–1964 — `measles_london/` (contested science)
Biweekly reported cases behind the Earn et al. (Nature 2001)
chaos-vs-seasonal-forcing controversy. Non-autonomous map
`F(I_t, I_{t−1}, I_{t−2}, sin φ, cos φ)`:
- one-step held-out R² = **0.963** (persistence 0.944)
- ablation: removing season drops to 0.958 — season contributes real
  but modest signal
- discovered equation contains incidence×cos(phase) interactions —
  transmission modulation by season, the forced-SIR mechanism,
  recovered without assuming it
- 2-year rollout correlation ≈ 0.4 — qualitative multi-annual
  structure captured, detailed long-term prediction degrades
  (consistent with published assessments of low-dimensional models)

### External baseline — PySINDy head-to-head
`baseline_benchmark/`: on Tribolium DS6 withheld replicate, our
map-SINDy log-space one-step R²=0.9685 vs PySINDy −1.19 (deg3, even
with the same log1p preprocessing) and persistence −1.91. PySINDy's
ODE+Euler reconstruction diverges on discrete-generation chaotic
data — a formulation-level advantage. PySR not run (needs Julia).

### Methodological result — sparsity drives generalization
`tribolium_ds3_baselines/baseline_comparison.txt`: on DS3
leave-one-treatment-out, sparse map-SINDy vs dense least-squares on
the SAME library vs persistence (log-space one-step R²):

| predictor | interior mean R² |
|---|---|
| sparse (NEUROVERSE) | **0.872** |
| dense OLS, same library | −16.99 |
| persistence | −2.10 |

Parsimony — not library expressiveness — is what allows the discovered
law to extrapolate across the bifurcation parameter. Dense fits
memorize collinearity and collapse on unseen treatments.

### Hudson Bay lynx–hare 1845–1935 — `lynx_hare/` (century-old controversy)
Elton & Nicholson's 1942 predator–prey hypothesis vs the revisionist
common-driver view. Granger-style ablation on next-year prediction
(log pelts, sparse quadratic+exp library, last ~30% held out):

| target | own lags | +cross lags | cross only |
|---|---|---|---|
| hare[t+1] | 0.489 | 0.333 | 0.130 |
| lynx[t+1] | 0.833 | 0.798 | 0.314 |

Cross-species terms *degrade* held-out prediction in both directions —
consistent with a shared exogenous cycle rather than direct
predator–prey coupling. Lynx is far more self-predictable than hare.
Suggestive, not conclusive (n=91, pelts are noisy proxies).

### Measles births covariate — extension of `measles_london/`
Adding annual birth rate as an exogenous input: R² 0.9631→0.9650 —
births enter the discovered law nonlinearly (x3², exp(x3) terms) but
contribute modestly; consistent with the literature (seasonality
dominates short-term prediction).

### Measles across 7 English cities — `measles_7cities/`
Same pathogen, 30x population gradient (London 8.2M → Newcastle
0.27M), 40 years weekly. Per-city seasonal map discovery:

| city | pop (M) | held-out R² |
|---|---|---|
| London | 8.17 | 0.886 |
| Birmingham | 1.10 | 0.772 |
| Liverpool | 0.75 | 0.681 |
| Sheffield | 0.49 | 0.741 |
| Bristol | 0.44 | 0.666 |
| Manchester | 0.66 | 0.602 |
| Newcastle | 0.27 | 0.418 |

**corr(log pop, R²) = 0.808** — larger cities are substantially more
predictable. Consistent with Earn et al.'s mechanism direction
(bigger populations → more regular dynamics), though one-step R²
conflates demographic noise with law structure — noted honestly.
All cities share the same law family (autoregressive + seasonal
interaction terms), differing in coefficients.

## II-bis. FLAGSHIP METHODOLOGICAL FINDING — the Lyapunov audit
`lyapunov_audit/` + `experiments/lyapunov_audit.py`

**One-step predictive accuracy does not imply dynamical fidelity.**

Sparse map discovery fits the conditional mean E[X_{n+1}|X_n].
Conditional averaging contracts phase-space volumes — it cannot
reproduce the expanding directions that generate chaos. Audit of the
largest Lyapunov exponent of every discovered map:

| dataset | one-step R² | discovered λ | true character |
|---|---|---|---|
| Lorenz-63 (control) | 0.9994 | −0.0000 | λ≈0.9 chaotic |
| Tribolium DS6 | 0.9685 | −0.0975 | documented chaotic |
| Chua circuit | 0.9859 | −0.0004 | chaotic hardware |
| Santa Fe laser | 0.9537 | +0.0056 | chaotic laser |

Every discovered law predicts superbly and is dynamically
**non-chaotic** — even the Lorenz control with R²=0.9994. Implications:

1. Predictive R² is necessary but NOT sufficient for dynamical
   validation. Equation discovery needs invariant-based checks
   (Lyapunov exponents, power spectra, attractor dimension).
2. For Tribolium specifically: a non-chaotic discovered skeleton is
   consistent with the hypothesis that observed irregularity is
   substantially demographic noise — directly relevant to the
   25-year chaos-vs-noise debate.
3. The discovered laws are best interpreted as *conditional-mean
   skeletons* — predictive summaries, not the deterministic dynamics.

**Formulation control (the fix).** The same Lorenz data + library run
through the ODE formulation (SINDy on Savitzky-Golay derivatives)
recovers the true vector field almost exactly
(x′=−10x+10y, y′≈28x−xz, z′=xy−2.67z — only the −y damping term is
missing) and its flow has Lyapunov spectrum **[+2.54, −3.11, −11.98]** —
max exponent POSITIVE, i.e. chaotic. Conclusion: chaos is not destroyed
by sparse regression but by the *map's one-step conditional-mean
objective*. For continuous-time chaotic systems the vector-field
formulation preserves sensitive dependence; for genuinely
discrete-generation systems (Tribolium) the chaos-preserving route is
a stochastic map (learn the residual distribution), not a
deterministic conditional mean.

**Stochastic-skeleton test** (`tribolium_stochastic/`): two noise
models on the DS6 skeleton ensemble:

- i.i.d. bootstrap residuals in log space: FAILS — ensemble mean
  crashes (L: 27 vs real 62), Jensen drift + absorbing boundary.
- **Demographic noise, std = k·sqrt(mean+1) in count space
  (variance ∝ mean, k estimated from training residuals): SUCCEEDS** —
  ensemble statistics match the real chaotic treatment:
  L 70/95 vs real 62/89, P 51/77 vs 54/79, A 36/67 vs 44/75
  (mean/std). The correct noise model is state-dependent demographic
  stochasticity, not additive i.i.d.

This is a positive result for chaos-consistent discovery: the
deterministic skeleton + demographic noise reproduces the observed
population variability — evidence consistent with the hypothesis that
Tribolium irregularity is driven by demographic stochasticity acting on
a discovered deterministic skeleton. Remaining mismatch: lag-1
autocorrelation (demo-ens +0.995 vs real −0.294) — the skeleton is too
persistent; richer noise structure (correlated/environmental noise)
needed for spectral fidelity.

## III. What this evidence supports

1. The engine recovers exact equations from noisy synthetic data (F1=1.0
   on 5/6 systems; honest partial on chaos).
2. On real data it produces predictive, validated models where ground
   truth is unknown — with honest failure reporting (ODE-on-chaos,
   extrapolation boundaries, identifiability limits).
3. Parametric and non-autonomous map discovery generalizes across
   experimental conditions — the closest thing to a methodological
   contribution currently in the project.
4. A full manuscript draft synthesizing the audit, formulation
   control, stochastic skeleton, Tribolium program, and baselines
   exists at `PAPER.md`.

## IV. Known limitations (documented, not hidden)

- Delay-embedded coordinates are reparametrizations → "effective" models.
- Polynomial libraries approximate non-polynomial nonlinearities.
- Parameter extrapolation fails; unobserved parameters break
  cross-condition prediction.
- Stochastic systems: one-step prediction is the meaningful metric.
