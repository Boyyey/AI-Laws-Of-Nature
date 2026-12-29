"""Scientific reporting — reproducible discovery reports."""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from pathlib import Path

import numpy as np


@dataclass
class DiscoveryReport:
    system_name: str
    state_names: list[str] = field(default_factory=list)
    config: dict = field(default_factory=dict)
    discovered_equations: list[str] = field(default_factory=list)
    ground_truth_equations: list[str] = field(default_factory=list)
    held_out_rmse: float = float("nan")
    held_out_r2: float = float("nan")
    structural_precision: float = 0.0
    structural_recall: float = 0.0
    structural_f1: float = 0.0
    term_details: dict = field(default_factory=dict)
    coefficient_summary: dict = field(default_factory=dict)
    gp_expressions: list[str] = field(default_factory=list)
    map_equations: list[str] = field(default_factory=list)
    map_one_step_r2: float = float("nan")
    experiment_proposals: list[str] = field(default_factory=list)
    notes: list[str] = field(default_factory=list)

    def to_markdown(self) -> str:
        lines = [
            f"# NEUROVERSE Discovery Report — `{self.system_name}`",
            "",
            "## Discovered equations",
            "",
            "```",
            *[f"d{sn}/dt = {e}" for sn, e in zip(
                self.state_names, self.discovered_equations)],
            "```",
            "",
            "## Ground truth (withheld from discovery)",
            "",
            "```",
            *self.ground_truth_equations,
            "```",
            "",
            "## Verification",
            "",
            f"- Held-out trajectory RMSE: **{self.held_out_rmse:.4g}**",
            f"- Held-out R²: **{self.held_out_r2:.4f}**",
            f"- Structural precision: **{self.structural_precision:.3f}**",
            f"- Structural recall: **{self.structural_recall:.3f}**",
            f"- Structural F1: **{self.structural_f1:.3f}**",
            "",
            "### Term-level detail",
            "",
            "| State | Found | Expected | Missing | Spurious |",
            "| ----- | ----- | -------- | ------- | -------- |",
        ]
        for sname, d in self.term_details.items():
            lines.append(
                f"| {sname} | {', '.join(d['found']) or '—'} | "
                f"{', '.join(d['expected']) or '—'} | "
                f"{', '.join(d['missing']) or '—'} | "
                f"{', '.join(d['spurious']) or '—'} |")
        if self.coefficient_summary:
            lines += ["", "## Coefficient stability (bootstrap)", "",
                      "| Term | mean | std | n |", "| ---- | ---- | --- | - |"]
            for k, v in sorted(self.coefficient_summary.items()):
                lines.append(f"| {k} | {v['mean']:.4g} | {v['std']:.4g} | {v['n']} |")
        if self.map_equations:
            lines += ["", "## Discovered map  x[n+1] = F(x[n])", "",
                      f"One-step held-out R²: **{self.map_one_step_r2:.4f}**", "",
                      "```",
                      *[f"{sn}[n+1] = {e}" for sn, e in zip(
                          self.state_names, self.map_equations)],
                      "```"]
        if self.gp_expressions:
            lines += ["", "## Evolutionary symbolic regression", "",
                      "```", *self.gp_expressions, "```"]
        if self.experiment_proposals:
            lines += ["", "## Proposed experiments (active learning)", ""]
            lines += [f"- {p}" for p in self.experiment_proposals]
        if self.notes:
            lines += ["", "## Notes", ""] + [f"- {n}" for n in self.notes]
        lines += ["", "---",
                  "*A convincing prediction is not a discovery. Competing",
                  "hypotheses that remain indistinguishable are reported,",
                  "not hidden.*", ""]
        return "\n".join(lines)

    def save(self, out_dir: str | Path) -> Path:
        out_dir = Path(out_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        md_path = out_dir / "report.md"
        json_path = out_dir / "report.json"
        md_path.write_text(self.to_markdown(), encoding="utf-8")
        payload = asdict(self)
        # numpy-safe
        def _clean(o):
            if isinstance(o, dict):
                return {k: _clean(v) for k, v in o.items()}
            if isinstance(o, (list, tuple)):
                return [_clean(v) for v in o]
            if isinstance(o, np.generic):
                return o.item()
            if isinstance(o, float) and (np.isnan(o) or np.isinf(o)):
                return None
            return o
        json_path.write_text(json.dumps(_clean(payload), indent=2),
                             encoding="utf-8")
        return md_path
