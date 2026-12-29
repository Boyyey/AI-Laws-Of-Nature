"""CONSTRAINT — dimensional analysis.

Tracks physical dimensions as exponent vectors over base units (M, L, T, ...).
A candidate equation is dimensionally consistent only if every additive term
on the RHS has the same dimensions as the LHS derivative.
"""

from __future__ import annotations

from dataclasses import dataclass

import sympy as sp

# canonical base dimensions
BASE_DIMS = ["M", "L", "T", "Q", "THETA"]  # mass, length, time, charge, temp


@dataclass(frozen=True)
class Unit:
    """A physical unit = exponent vector over BASE_DIMS."""
    dims: tuple[int, ...]

    def __post_init__(self):
        object.__setattr__(self, "dims", tuple(int(d) for d in self.dims))

    @staticmethod
    def dimensionless() -> "Unit":
        return Unit((0,) * len(BASE_DIMS))

    @staticmethod
    def from_dict(d: dict[str, int]) -> "Unit":
        vec = [0] * len(BASE_DIMS)
        for k, v in d.items():
            vec[BASE_DIMS.index(k)] = v
        return Unit(tuple(vec))

    def __mul__(self, other: "Unit") -> "Unit":
        return Unit(tuple(a + b for a, b in zip(self.dims, other.dims)))

    def __truediv__(self, other: "Unit") -> "Unit":
        return Unit(tuple(a - b for a, b in zip(self.dims, other.dims)))

    def __pow__(self, n: int) -> "Unit":
        return Unit(tuple(a * n for a in self.dims))

    def __eq__(self, other):
        return isinstance(other, Unit) and self.dims == other.dims

    def __hash__(self):
        return hash(self.dims)

    def __repr__(self):
        if self == Unit.dimensionless():
            return "1"
        parts = []
        for name, e in zip(BASE_DIMS, self.dims):
            if e == 1:
                parts.append(name)
            elif e != 0:
                parts.append(f"{name}^{e}")
        return "*".join(parts) if parts else "1"


# common units
METER = Unit.from_dict({"L": 1})
SECOND = Unit.from_dict({"T": 1})
KILOGRAM = Unit.from_dict({"M": 1})
NEWTON = KILOGRAM * METER / (SECOND ** 2)   # M L T^-2
JOULE = NEWTON * METER


def check_additive_consistency(terms_with_units: list[tuple[str, Unit]],
                               lhs_unit: Unit) -> tuple[bool, list[str]]:
    """Every additive term must share the LHS unit dimensions."""
    problems = []
    for name, u in terms_with_units:
        if u != lhs_unit:
            problems.append(f"term '{name}' has units {u}, expected {lhs_unit}")
    return len(problems) == 0, problems


def sympy_dimensional_check(expr, symbol_units: dict[str, Unit]) -> bool:
    """Naive dimensional check for sympy expressions: substitute units as
    symbols is complex; instead we verify that the expression's inferred
    unit equals expected by tracking operations. Returns True if consistent.
    """
    # For the current scope we rely on check_additive_consistency applied to
    # discovered library terms. This function is a placeholder hook for
    # future symbolic-unit inference.
    return True
