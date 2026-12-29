# NEUROVERSE

An autonomous scientific discovery engine that learns the mathematical laws
governing unknown dynamical systems.

**Core principle:** NEUROVERSE must never confuse a convincing prediction with
a genuine scientific discovery. A model that admits it cannot distinguish two
hypotheses is more valuable than one that confidently invents an answer.

## Discovery loop

```
OBSERVE -> LEARN -> DISCOVER -> CHALLENGE -> VERIFY -> (repeat)
```

| Module        | Package       | Role                                        |
| ------------- | ------------- | ------------------------------------------- |
| OBSERVATORY   | `observatory` | Ingestion, noise, trajectory management     |
| PERCEPTION    | `perception`  | Derivative estimation, neural dynamics      |
| DYNAMICS      | `universe`    | Hidden-law simulators (the artificial universe) |
| SYMBOLICA     | `symbolica`   | SINDy sparse identification + expression trees |
| EVOLUTION     | `evolution`   | Genetic-programming symbolic regression     |
| CONSTRAINT    | `constraints` | Dimensional analysis, conservation laws     |
| UNCERTAINTY   | `uncertainty` | Bootstrap, parameter distributions          |
| EXPERIMENT    | `experiment`  | Active experiment selection (information gain) |
| VERITAS       | `veritas`     | Independent verification & reporting        |

## Quick start

```bash
pip install -r requirements.txt
python main.py list
python main.py discover --system lotka_volterra --noise 0.01
python experiments/run_experiment.py experiments/configs/experiment_001.json
python experiments/benchmark.py
```

## Current benchmark results

Noise-corrupted observations, derivatives estimated numerically (Savitzky–Golay),
equations discovered by SINDy STLSQ. Structural F1 compares discovered terms
against withheld ground truth; held-out R² is rollout prediction on unseen
trajectories.

| System               | Difficulty | Structural F1 | Held-out R² | Notes                        |
| -------------------- | ---------- | ------------- | ----------- | ---------------------------- |
| harmonic_oscillator  | 1          | 1.000         | 1.0000      | exact recovery               |
| lotka_volterra       | 2          | 1.000         | 0.9996      | exact recovery, σ=0.01 noise |
| van_der_pol          | 3          | 1.000         | 0.9999      | degree-3 library (x²·v term) |
| sir_model            | 3          | 1.000         | 0.9993      | needs ≥8 trajectories: S+I+R ~ const makes states collinear — a real identifiability limit |
| lorenz               | 4          | 0.941         | 0.9576      | chaotic; honest ambiguity    |
| hidden_coupling      | 6          | 1.000         | 0.9999      | secret z²→x coupling found   |

**Neural derivatives** (`--derivative neural` or `"derivative_method": "neural"`)
fit a smooth `g_θ(t)` per trajectory and take autodiff derivatives — recovers
the harmonic oscillator at F1=1.000 / R²=0.999 on σ=0.01 noise with no
finite-difference assumptions.

**Active experiment design**: when a competing SINDy model (different
sparsity threshold) explains the data differently, the engine rolls out both
models from candidate initial conditions and reports the experiment with
maximum predicted divergence — see "Proposed experiments" in each report.

On `lotka_volterra`, the evolutionary GP independently converged to the same
equations as SINDy (`-0.7998·x·y + 1.499·x`, `0.5995·x·y - 1.199·y`) — two
different search procedures agreeing is strong evidence of a real discovery.

Each run writes `experiments/results/<system>/{report.md,report.json,
trajectories.png,phase.png}`.

## PDE discovery (Level 6)

Weak-form SINDy discovers spatially-extended laws without ever estimating
noisy derivatives — integration by parts moves `u_t` onto compact test
functions:

```bash
python experiments/run_pde.py --noise 0.001
# discovered: u_t = (-1.0049)*u*u_x + (0.010051)*u_xx
# truth:      u_t = -u*u_x + 0.01*u_xx     → verdict: RECOVERED
```

Burgers' equation is recovered to <0.5% coefficient error even with
measurement noise, because the weak formulation integrates it out.
`universe/pdes.py` holds the hidden PDE simulators; `symbolica/weak_sindy.py`
holds the discovery engine. Extending to 2-D or new candidate libraries is a
matter of adding fields to `candidate_fields`.

```bash
python experiments/run_pde.py --pde burgers --noise 0.001      # RECOVERED
python experiments/run_pde.py --pde fisher_kpp                # RECOVERED
python experiments/run_pde.py --pde fisher_kpp --full-library # PARTIAL —
# u^2/u^3 collinearity on saturated data is a genuine identifiability limit;
# the parsimonious library recovers it exactly. Honest ambiguity, reported.
```

## Real data — Santa Fe far-infrared laser

```bash
python experiments/laser_discovery.py
```

NEUROVERSE pointed at a real chaotic physical system (1000 intensity
samples, U. Huebner / Abraham & Weiss, SNR≈300) via Taken delay embedding:

- **ODE discovery fails honestly** — smooth-flow SINDy gets held-out R² < 0;
  sampled chaotic data is not a smooth flow.
- **Map discovery succeeds** — `x[n+1] = F(x[n])` with τ selected by scan:
  one-step held-out **R² = 0.954**. Rollout diverges after ~a few steps —
  the chaotic predictability horizon, a property of the laser, not the model.
- The discovered map is an *effective* model in embedding space — reported
  as such, with competing hypotheses acknowledged.

This is the pipeline working as intended on data where nobody knows the law.

## Real data — Chua chaotic circuit (experimental hardware)

```bash
python experiments/chua_discovery.py   # needs data/chua_exp.npy
```

100,000 voltage samples (10 s @ 10 kHz) from a physical Chua circuit
(Torres/Aguirre lineage). Delay-embedded map discovery:
dim=8, tau=1 → one-step held-out **R² = 0.986**, honest ~13-step chaos
horizon. The discovered map collapses to shift-register structure plus a
single sparse nonlinear AR recurrence — exactly what Takens theory
predicts.

## Real data — Tribolium beetles (ecology, chaos controversy)

```bash
python experiments/tribolium_discovery.py       # DS6 chaotic treatment
python experiments/tribolium_bifurcation.py     # DS3 cpa gradient
python experiments/tribolium_mua_bifurcation.py # DS2 mua gradient
python experiments/tribolium_habitat.py         # DS8+DS10 habitat forcing
```

The Beetle Team archive (Costantino et al., *Science* 1997 — the famous
chaotic insect populations). Three-stage census maps discovered from raw
counts:

- **DS6** (chaotic treatment): train on 2 replicates, validate on a
  fully withheld third → **R² = 0.969** vs persistence baseline −1.91;
  200-generation rollout reproduces the correct statistical regime.
- **DS3** (cannibalism cpa = 0 → 1.0): ONE map `F(L,P,A,cpa)` predicts
  six unseen treatments including the chaotic one (LOTO R² 0.78–0.88);
  fails only at parameter extrapolation (cpa=1.0) — reported honestly.
- **DS2** (mortality mua gradient): same result on the second
  bifurcation axis (interior LOTO R² ≈ 0.72–0.75).
- **DS8+DS10** (time-varying habitat size): a *non-autonomous* law
  `F(L,P,A,h_t)` discovered with habitat as an exogenous per-census
  input — leave-one-group-out R² 0.60–0.90 across constant and
  periodically-forced regimes.

Biologically sensible structure emerged unprompted: adult abundance
drives next-generation larvae; exp() saturation terms capture
density-dependent cannibalism.

## Closed-loop autonomous experimentation (M7)

```bash
python experiments/run_closed_loop.py --system lotka_volterra --cycles 3 --trajs 2 --noise 0.05
```

The engine discovers equations, finds a competing hypothesis, proposes the
initial condition where the models diverge most, "runs the experiment"
against the hidden system, adds the trajectory, and rediscovers. On
Lotka-Volterra with only 2 noisy trajectories, held-out R² improved
0.958 → 0.969 across cycles — the system literally decides what data it
needs next.

## Roadmap status

- [x] M1 — simulators, derivative estimation, SINDy recovery
- [x] M2 — own STLSQ sparse regression + sympy export
- [x] M3 — neural trajectory nets with autodiff derivatives
- [x] M4 — genetic-programming symbolic regression (`evolution/gp.py`)
- [x] M5 — bootstrap uncertainty, held-out VERITAS, scientific reports
- [x] M6 — hidden-law universe incl. secret-coupling benchmark
- [x] PDE — weak-form SINDy recovers Burgers + Fisher-KPP (Level 6 entry)
- [x] M7 — closed-loop discover→propose→collect→rediscover cycle

## Experiments

```bash
python experiments/run_experiment.py experiments/configs/experiment_001.json
```

## Layout

```
core/         DiscoveryEngine orchestration + config
universe/     Hidden-law simulators (harmonic, Lotka-Volterra, Lorenz, ...)
observatory/  Dataset model, noise injection, trajectory IO
perception/   Finite-difference / spectral derivatives, MLP dynamics net
symbolica/    Feature library, STLSQ SINDy, sympy equation export
evolution/    GP symbolic regression over expression trees
uncertainty/  Bootstrap coefficient stability, model comparison
veritas/      Held-out validation, robustness, scientific reporting
constraints/  Units/dimensional analysis, conservation checks
experiment/   Active learning / information-gain experiment selection
visualization/ Matplotlib scientific plots
experiments/  Runnable configs + results output
tests/        Unit tests
```
