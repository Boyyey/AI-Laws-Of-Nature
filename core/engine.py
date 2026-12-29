"""OBSERVATORY -> PERCEPTION -> SYMBOLICA -> EVOLUTION -> UNCERTAINTY -> VERITAS.

The NEUROVERSE discovery engine. Ground truth never enters this module;
VERITAS receives it only for scoring.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from core.config import ExperimentConfig
from observatory.dataset import ObservationDataset
from observatory.ingestion import from_universe
from perception import dataset_derivatives
from symbolica import SINDyDiscovery
from universe.systems import DynamicsSystem, get_system
from veritas import (DiscoveryReport, structural_score, validate_held_out)


@dataclass
class DiscoveryResult:
    config: ExperimentConfig
    system_name: str
    equations: list          # list[DiscoveredEquation]
    library_term_count: int
    train_r2: list[float]
    report: DiscoveryReport
    gp_results: list = field(default_factory=list)
    bootstrap_result: object = None
    train_dataset: ObservationDataset | None = None
    test_dataset: ObservationDataset | None = None


class DiscoveryEngine:
    """Runs one full discovery cycle on a hidden universe system."""

    def __init__(self, config: ExperimentConfig):
        self.config = config

    # -- pipeline stages ------------------------------------------------------
    def observe(self, system: DynamicsSystem) -> tuple[ObservationDataset, ObservationDataset]:
        """OBSERVE: simulate hidden system, add noise, split train/holdout."""
        cfg = self.config
        full = from_universe(system, cfg.n_trajectories + cfg.n_holdout,
                             cfg.t_span, cfg.n_points,
                             noise_sigma=cfg.noise_sigma, seed=cfg.seed)
        train, test = full.hold_out(n_holdout=cfg.n_holdout)
        # keep only the intended number of train trajectories
        train.trajectories = train.trajectories[:cfg.n_trajectories]
        return train, test

    def learn(self, train: ObservationDataset):
        """LEARN: estimate derivatives from observations only."""
        if self.config.derivative_method == "neural":
            from perception import dataset_neural_derivatives
            X, dX = dataset_neural_derivatives(
                train, hidden=self.config.nn_hidden,
                epochs=self.config.nn_epochs, seed=self.config.seed)
            return X, dX
        X, dX = dataset_derivatives(
            train, method=self.config.derivative_method,
            window=self.config.savgol_window,
            polyorder=self.config.savgol_polyorder)
        return X, dX

    def discover(self, X, dX, state_names):
        """DISCOVER: SINDy sparse regression -> candidate equations."""
        sindy = SINDyDiscovery(degree=self.config.library_degree,
                               alpha=self.config.sindy_alpha,
                               threshold=self.config.sindy_threshold,
                               include_trig=self.config.include_trig,
                               include_exp=self.config.include_exp)
        equations, library = sindy.fit(X, dX, state_names)
        return equations, library

    def evolve(self, X, dX, state_names):
        """EVOLUTION: genetic-programming symbolic regression."""
        if not self.config.run_gp or self.config.gp_generations <= 0:
            return []
        from evolution import SymbolicRegressionGP
        gp = SymbolicRegressionGP(
            population_size=self.config.gp_population,
            generations=self.config.gp_generations,
            complexity_penalty=self.config.gp_complexity_penalty,
            seed=self.config.seed + 1)
        return gp.fit_all(X, dX, state_names)

    def quantify_uncertainty(self, X, dX, state_names):
        """UNCERTAINTY: bootstrap coefficient stability."""
        if not self.config.run_bootstrap or self.config.n_bootstrap <= 0:
            return None
        from uncertainty import bootstrap_sindy
        sindy = SINDyDiscovery(degree=self.config.library_degree,
                               alpha=self.config.sindy_alpha,
                               threshold=self.config.sindy_threshold,
                               include_trig=self.config.include_trig,
                               include_exp=self.config.include_exp)
        return bootstrap_sindy(X, dX, state_names, sindy=sindy,
                               n_boot=self.config.n_bootstrap,
                               seed=self.config.seed + 2)

    # -- main entry ------------------------------------------------------------
    def run(self, system_name: str | None = None) -> DiscoveryResult:
        cfg = self.config
        system = get_system(system_name or cfg.system)

        train, test = self.observe(system)
        X, dX = self.learn(train)
        state_names = list(system.state_names)

        equations, library = self.discover(X, dX, state_names)
        train_r2 = [eq.r_squared for eq in equations]

        gp_results = self.evolve(X, dX, state_names)
        boot = self.quantify_uncertainty(X, dX, state_names)

        # CHALLENGE + VERIFY on held-out trajectories
        rmse, r2, per_traj = validate_held_out(equations, test)
        prec, rec, f1, term_details = (0.0, 0.0, 0.0, {})
        if system.expected_terms:
            prec, rec, f1, term_details = structural_score(
                equations, system.expected_terms)

        coef_summary = {}
        if boot is not None:
            from uncertainty import coefficient_summary
            coef_summary = coefficient_summary(boot)

        # EXPERIMENT: if a competing model explains the data almost as
        # well, propose the observation that best distinguishes them.
        proposals = self._propose_experiments(X, dX, state_names, equations)

        report = DiscoveryReport(
            system_name=system.name,
            state_names=state_names,
            config=cfg.to_dict(),
            discovered_equations=[eq.expression_str() for eq in equations],
            ground_truth_equations=system.truth_equations(),
            held_out_rmse=rmse,
            held_out_r2=r2,
            structural_precision=prec,
            structural_recall=rec,
            structural_f1=f1,
            term_details=term_details,
            coefficient_summary=coef_summary,
            gp_expressions=[g.expression_str for g in gp_results],
            experiment_proposals=proposals,
            notes=self._notes(system, equations, rmse, r2, f1),
        )

        return DiscoveryResult(
            config=cfg, system_name=system.name, equations=equations,
            library_term_count=library.n_terms, train_r2=train_r2,
            report=report, gp_results=gp_results, bootstrap_result=boot,
            train_dataset=train, test_dataset=test,
        )

    def _propose_experiments(self, X, dX, state_names, equations) -> list[str]:
        """EXPEDITION stage: find a competing hypothesis and the experiment
        that would maximally distinguish it from the primary discovery."""
        cfg = self.config
        if not cfg.run_experiment_design:
            return []
        try:
            from experiment import propose_experiment
            from symbolica import SINDyDiscovery
            # competitor: same library, stricter sparsity -> simpler model
            alt_sindy = SINDyDiscovery(
                degree=cfg.library_degree, alpha=cfg.sindy_alpha,
                threshold=cfg.sindy_threshold * 1.5,
                include_trig=cfg.include_trig, include_exp=cfg.include_exp)
            alt_eqs, _ = alt_sindy.fit(X, dX, state_names)
            same = all(
                {t.name for t in a.terms} == {t.name for t in b.terms}
                for a, b in zip(equations, alt_eqs))
            if same:
                return []
            lo = X.min(axis=0) - 0.25 * (X.max(axis=0) - X.min(axis=0))
            hi = X.max(axis=0) + 0.25 * (X.max(axis=0) - X.min(axis=0))
            prop = propose_experiment(
                equations, alt_eqs, (lo, hi), t_span=cfg.t_span,
                n_candidates=cfg.experiment_candidates, seed=cfg.seed + 3)
            if prop.predicted_divergence <= 0:
                return []
            return [prop.description +
                    f" (competing model: {'; '.join(e.expression_str() for e in alt_eqs)})"]
        except Exception:
            return []

    def _notes(self, system, equations, rmse, r2, f1) -> list[str]:
        notes = []
        if rmse > 1.0:
            notes.append("Held-out RMSE is large — the discovered model may "
                         "not generalize beyond the training regime.")
        if f1 < 0.99 and system.expected_terms:
            notes.append("Structural recovery is incomplete: some true terms "
                         "were missed or spurious terms were added. Multiple "
                         "equations may explain the finite data — see term detail.")
        if r2 < 0.9:
            notes.append("Low held-out R² suggests under-fitting or chaotic "
                         "divergence (expected for chaotic systems like Lorenz "
                         "beyond the predictability horizon).")
        n_terms = sum(eq.n_terms for eq in equations)
        if n_terms == 0:
            notes.append("No terms survived thresholding — try lowering "
                         "sindy_threshold or increasing data quality.")
        return notes
