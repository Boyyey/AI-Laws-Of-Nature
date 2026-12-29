"""Closed-loop autonomous experimentation (M7).

The full cycle:

    DISCOVER  ->  PROPOSE EXPERIMENT  ->  COLLECT DATA  ->  REDISCOVER

The engine finds a competing hypothesis, picks the initial condition where
the two models diverge most, "runs the experiment" against the hidden
system, adds the trajectory to the dataset, and re-discovers.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from core.config import ExperimentConfig
from core.engine import DiscoveryEngine
from observatory.dataset import ObservationDataset, Trajectory
from symbolica import SINDyDiscovery
from universe.systems import DynamicsSystem, simulate
from veritas import structural_score, validate_held_out


@dataclass
class CycleRecord:
    cycle: int
    discovered: list[str]
    structural_f1: float
    held_out_r2: float
    proposal: str | None = None
    divergence: float = 0.0


@dataclass
class ClosedLoopResult:
    system_name: str
    cycles: list[CycleRecord] = field(default_factory=list)
    final_equations: list = field(default_factory=list)
    improvement: dict = field(default_factory=dict)


def _competitor_equations(X, dX, state_names, cfg) -> list | None:
    """Build a competing model: richer library or stricter sparsity."""
    variants = [
        dict(degree=cfg.library_degree + 1, threshold=cfg.sindy_threshold),
        dict(degree=cfg.library_degree, threshold=cfg.sindy_threshold * 1.5),
    ]
    primary_terms = None
    for v in variants:
        try:
            sindy = SINDyDiscovery(
                degree=min(v["degree"], 3), alpha=cfg.sindy_alpha,
                threshold=v["threshold"],
                include_trig=cfg.include_trig, include_exp=cfg.include_exp)
            eqs, _ = sindy.fit(X, dX, state_names)
            terms = [{t.name for t in e.terms} for e in eqs]
            if primary_terms is None:
                primary_terms = terms
            elif terms != primary_terms:
                return eqs
        except Exception:
            continue
    return None


def run_closed_loop(system: DynamicsSystem, cfg: ExperimentConfig,
                    n_cycles: int = 2, seed: int = 0) -> ClosedLoopResult:
    engine = DiscoveryEngine(cfg)
    rng = np.random.default_rng(seed)
    result = ClosedLoopResult(system_name=system.name)

    # initial observation
    train, test = engine.observe(system)

    for cycle in range(n_cycles + 1):
        X, dX = engine.learn(train)
        state_names = list(system.state_names)
        equations, _ = engine.discover(X, dX, state_names)

        rmse, r2, _ = validate_held_out(equations, test)
        f1 = 0.0
        if system.expected_terms:
            _, _, f1, _ = structural_score(equations, system.expected_terms)

        rec = CycleRecord(
            cycle=cycle,
            discovered=[e.expression_str() for e in equations],
            structural_f1=f1, held_out_r2=r2)
        result.cycles.append(rec)
        result.final_equations = equations

        if cycle == n_cycles:
            break

        # --- EXPERIMENT: propose, run, collect -------------------------
        alt = _competitor_equations(X, dX, state_names, cfg)
        proposal_text, x0_new = None, None
        if alt is not None:
            try:
                from experiment import propose_experiment
                lo = X.min(axis=0) - 0.25 * (X.max(axis=0) - X.min(axis=0))
                hi = X.max(axis=0) + 0.25 * (X.max(axis=0) - X.min(axis=0))
                prop = propose_experiment(
                    equations, alt, (lo, hi), t_span=cfg.t_span,
                    n_candidates=cfg.experiment_candidates,
                    seed=cfg.seed + 10 + cycle)
                proposal_text = prop.description
                rec.proposal = proposal_text
                rec.divergence = prop.predicted_divergence
                x0_new = prop.initial_state
            except Exception:
                pass
        if x0_new is None:
            # no competing model: explore a random uncovered region anyway
            x0_new = rng.uniform(
                train.trajectories[0].X.min(axis=0),
                train.trajectories[0].X.max(axis=0))
            proposal_text = (f"exploratory run at x0={np.round(x0_new,3).tolist()} "
                             f"(no competing model — maximizing coverage)")
            rec.proposal = proposal_text

        # "run the experiment" against the hidden system
        t_new, X_new = simulate(system, x0_new, cfg.t_span, cfg.n_points,
                                noise_sigma=cfg.noise_sigma, rng=rng)
        train.add(Trajectory(t=t_new, X=X_new, state_names=state_names,
                             source="active_experiment",
                             metadata={"cycle": cycle}))

    f0, f1 = result.cycles[0].structural_f1, result.cycles[-1].structural_f1
    r0, r1 = result.cycles[0].held_out_r2, result.cycles[-1].held_out_r2
    result.improvement = {
        "structural_f1_delta": f1 - f0,
        "held_out_r2_delta": r1 - r0,
    }
    return result
