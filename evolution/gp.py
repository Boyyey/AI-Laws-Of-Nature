"""EVOLUTION — genetic-programming symbolic regression.

Expression trees are evolved to fit dx_i/dt directly from state variables.
Fitness trades predictive accuracy against expression complexity:

    J(E) = MSE(E) + lambda * complexity(E)

Operators: + - * / sin cos exp tanh, protected against domain errors.
"""

from __future__ import annotations

import math
import random
from dataclasses import dataclass, field

import numpy as np

OPS = {
    "+": lambda a, b: a + b,
    "-": lambda a, b: a - b,
    "*": lambda a, b: a * b,
    "/": lambda a, b: np.where(np.abs(b) > 1e-12, a / np.where(np.abs(b) > 1e-12, b, 1.0), 0.0),
    "sin": lambda a: np.sin(a),
    "cos": lambda a: np.cos(a),
    "exp": lambda a: np.exp(np.clip(a, -30, 30)),
    "tanh": lambda a: np.tanh(a),
}
BINOPS = ["+", "-", "*", "/"]
UNOPS = ["sin", "cos", "exp", "tanh"]
MAX_DEPTH = 4


@dataclass
class Node:
    kind: str            # 'op' | 'var' | 'const'
    value: object = None  # op name, variable index, or float
    children: list = field(default_factory=list)

    # -- construction helpers -------------------------------------------------
    @staticmethod
    def var(i: int) -> "Node":
        return Node("var", i)

    @staticmethod
    def const(c: float) -> "Node":
        return Node("const", float(c))

    @staticmethod
    def op(name: str, *children: "Node") -> "Node":
        return Node("op", name, list(children))

    # -- properties ------------------------------------------------------------
    @property
    def depth(self) -> int:
        if not self.children:
            return 0
        return 1 + max(c.depth for c in self.children)

    @property
    def size(self) -> int:
        return 1 + sum(c.size for c in self.children)

    # -- evaluation ------------------------------------------------------------
    def eval(self, X: np.ndarray) -> np.ndarray:
        """X: (n, d) -> (n,) predictions."""
        if self.kind == "var":
            return X[:, self.value]
        if self.kind == "const":
            return np.full(X.shape[0], float(self.value))
        fn = OPS[self.value]
        if self.value in BINOPS:
            return fn(self.children[0].eval(X), self.children[1].eval(X))
        return fn(self.children[0].eval(X))

    def __repr__(self) -> str:
        if self.kind == "var":
            return f"x{self.value}"
        if self.kind == "const":
            return f"{self.value:.4g}"
        if self.value in BINOPS:
            return f"({self.children[0]!r}{self.value}{self.children[1]!r})"
        return f"{self.value}({self.children[0]!r})"

    def to_sympy(self):
        import sympy as sp
        if self.kind == "var":
            return sp.Symbol(f"x{self.value}")
        if self.kind == "const":
            return sp.Float(self.value)
        if self.value in BINOPS:
            a, b = (c.to_sympy() for c in self.children)
            return {"+": a + b, "-": a - b, "*": a * b, "/": a / b}[self.value]
        return getattr(sp, self.value)(self.children[0].to_sympy())


def _random_tree(rng: random.Random, dim: int, depth: int) -> Node:
    if depth <= 0 or rng.random() < 0.3:
        if rng.random() < 0.7:
            return Node.var(rng.randrange(dim))
        return Node.const(round(rng.uniform(-3, 3), 3))
    if rng.random() < 0.6:
        return Node.op(rng.choice(BINOPS),
                       _random_tree(rng, dim, depth - 1),
                       _random_tree(rng, dim, depth - 1))
    return Node.op(rng.choice(UNOPS), _random_tree(rng, dim, depth - 1))


def _random_subtree(node: Node, rng: random.Random) -> Node:
    """Return a random subtree of node (including node itself)."""
    candidates = [node]
    for c in node.children:
        candidates.append(_random_subtree(c, rng))
    return rng.choice(candidates)


def _replace_subtree(node: Node, target: Node, donor: Node) -> Node:
    """Return copy of node with first occurrence of target replaced by donor."""
    if node is target:
        return donor
    if node.children:
        return Node(node.kind, node.value,
                    [_replace_subtree(c, target, donor) for c in node.children])
    return Node(node.kind, node.value, [])


def _mutate(node: Node, rng: random.Random, dim: int) -> Node:
    if node.kind == "const" and rng.random() < 0.5:
        return Node.const(round(node.value + rng.uniform(-0.5, 0.5), 3))
    if node.kind == "var" and rng.random() < 0.3:
        return Node.var(rng.randrange(dim))
    if node.kind == "op":
        node = Node(node.kind, node.value, list(node.children))
        i = rng.randrange(len(node.children))
        node.children[i] = _mutate(node.children[i], rng, dim)
    return node


def _iter_const_paths(node: Node, path: tuple = ()):
    if node.kind == "const":
        yield path
    for i, c in enumerate(node.children):
        yield from _iter_const_paths(c, path + (i,))


def _node_at(node: Node, path: tuple) -> Node:
    for i in path:
        node = node.children[i]
    return node


def _set_at(node: Node, path: tuple, new: Node) -> Node:
    """Copy-on-write subtree replacement (does not mutate `node`)."""
    if not path:
        return new
    children = list(node.children)
    children[path[0]] = _set_at(children[path[0]], path[1:], new)
    return Node(node.kind, node.value, children)


def _polish_constants(node: Node, score_fn, passes: int = 2,
                      span: float = 1.0, n_cand: int = 21) -> tuple[Node, float]:
    """Coordinate descent on constant leaves — constants are the hardest
    part for mutation to hit exactly, so we optimize them directly."""
    best_score = score_fn(node)
    for _ in range(passes):
        improved = False
        for path in list(_iter_const_paths(node)):
            cur = _node_at(node, path).value
            best_v = cur
            for cand in np.linspace(cur - span, cur + span, n_cand):
                trial = _set_at(node, path, Node.const(float(cand)))
                s = score_fn(trial)
                if s < best_score:
                    best_score, best_v = s, float(cand)
            node = _set_at(node, path, Node.const(best_v))
            improved = improved or best_v != cur
        if not improved:
            break
    return node, best_score


@dataclass
class GPResult:
    expression: Node
    expression_str: str
    sympy_expr: object
    mse: float
    complexity: int
    fitness: float
    generations: int


class SymbolicRegressionGP:
    """Evolve one equation at a time (one per state derivative)."""

    def __init__(self, population_size: int = 200, generations: int = 60,
                 tournament_size: int = 5, complexity_penalty: float = 1e-4,
                 elite_frac: float = 0.05, mutation_rate: float = 0.3,
                 crossover_rate: float = 0.9, seed: int = 0,
                 max_depth: int = MAX_DEPTH):
        self.population_size = population_size
        self.generations = generations
        self.tournament_size = tournament_size
        self.complexity_penalty = complexity_penalty
        self.elite_frac = elite_frac
        self.mutation_rate = mutation_rate
        self.crossover_rate = crossover_rate
        self.max_depth = max_depth
        self.rng = random.Random(seed)
        self.np_rng = np.random.default_rng(seed)

    def _fitted_seed(self, X: np.ndarray, y: np.ndarray, dim: int) -> Node:
        """Low-order template whose constants are fitted by least squares.

        A sum of coef_k * monomial_k is LINEAR in the coefs, so we solve
        for them exactly — giving the population structurally-correct
        candidates with (near-)optimal constants from generation 0.
        """
        rng = self.rng
        n = X.shape[0]
        # candidate monomials: [], [i], [i,j] with i<=j  (empty = constant)
        monos: list[tuple[int, ...]] = [()]
        for i in range(dim):
            monos.append((i,))
        for i in range(dim):
            for j in range(i, dim):
                monos.append((i, j))
        k = rng.randint(2, min(4, len(monos)))
        chosen = rng.sample(monos, k)
        # always include at least one variable monomial
        if all(len(m) == 0 for m in chosen):
            chosen[0] = (rng.randrange(dim),)

        M = np.column_stack([
            np.prod(X[:, list(m)], axis=1) if m else np.ones(n)
            for m in chosen
        ])
        coef, *_ = np.linalg.lstsq(M, y, rcond=None)

        def mono_node(m: tuple[int, ...]) -> Node:
            node = Node.const(1.0)
            for i in m:
                node = Node.op("*", node, Node.var(i))
            return node

        terms = []
        for c, m in zip(coef, chosen):
            if abs(c) < 1e-10:
                continue
            term = mono_node(m)
            if m:  # fold coefficient into a multiply node
                term = Node.op("*", Node.const(float(c)), term)
            else:
                term = Node.const(float(c))
            terms.append(term)
        if not terms:
            return Node.var(rng.randrange(dim))
        node = terms[0]
        for t in terms[1:]:
            node = Node.op("+", node, t)
        return node

    def _fitness(self, node: Node, X: np.ndarray, y: np.ndarray) -> float:
        try:
            pred = node.eval(X)
            if not np.all(np.isfinite(pred)):
                return float("inf")
            mse = float(np.mean((pred - y) ** 2))
        except Exception:
            return float("inf")
        return mse + self.complexity_penalty * node.size

    def _tournament(self, pop: list[Node], scores: list[float]) -> Node:
        idx = self.np_rng.choice(len(pop), size=self.tournament_size,
                                 replace=False)
        best = min(idx, key=lambda i: scores[i])
        return pop[best]

    def _crossover(self, a: Node, b: Node) -> Node:
        ta = _random_subtree(a, self.rng)
        tb = _random_subtree(b, self.rng)
        child = _replace_subtree(a, ta, tb)
        if child.depth > self.max_depth:
            return a
        return child

    def evolve(self, X: np.ndarray, y: np.ndarray, dim: int) -> GPResult:
        """Evolve a single expression fitting y ~ f(X)."""
        X = np.asarray(X, dtype=float)
        y = np.asarray(y, dtype=float)

        pop = [_random_tree(self.rng, dim, self.max_depth)
               for _ in range(self.population_size)]
        # warm-start: inject simple linear/quadratic templates — most
        # scientific laws are low-order, and this preserves diversity
        # against premature convergence to transcendental approximations.
        n_seed = max(4, self.population_size // 4)
        for i in range(n_seed):
            pop[i] = self._fitted_seed(X, y, dim)
        scores = [self._fitness(n, X, y) for n in pop]

        n_elite = max(1, int(self.population_size * self.elite_frac))

        for gen in range(self.generations):
            order = np.argsort(scores)
            elites = [pop[i] for i in order[:n_elite]]
            new_pop = list(elites)
            while len(new_pop) < self.population_size:
                p1 = self._tournament(pop, scores)
                p2 = self._tournament(pop, scores)
                if self.rng.random() < self.crossover_rate:
                    child = self._crossover(p1, p2)
                else:
                    child = p1
                if self.rng.random() < self.mutation_rate:
                    child = _mutate(child, self.rng, dim)
                if child.depth > self.max_depth:
                    child = p1
                new_pop.append(child)
            pop = new_pop
            scores = [self._fitness(n, X, y) for n in pop]
            # polish constants of the top few individuals — unpolished
            # seeds with the right STRUCTURE but wrong constants would
            # otherwise be discarded before they can prove themselves.
            order = np.argsort(scores)
            for i in order[: min(5, self.population_size)]:
                polished, pscore = _polish_constants(
                    pop[i], lambda n: self._fitness(n, X, y))
                if pscore < scores[i]:
                    pop[i] = polished
                    scores[i] = pscore

        best_i = int(np.argmin(scores))
        best = pop[best_i]
        # final deep polish on the winner
        best, best_score = _polish_constants(
            best, lambda n: self._fitness(n, X, y),
            passes=4, span=2.0, n_cand=41)
        scores[best_i] = min(scores[best_i], best_score)
        try:
            sympy_expr = best.to_sympy()
        except Exception:
            sympy_expr = None
        return GPResult(
            expression=best,
            expression_str=repr(best),
            sympy_expr=sympy_expr,
            mse=scores[best_i] - self.complexity_penalty * best.size,
            complexity=best.size,
            fitness=scores[best_i],
            generations=self.generations,
        )

    def fit_all(self, X: np.ndarray, dX: np.ndarray,
                state_names: list[str]) -> list[GPResult]:
        """Evolve one expression per state derivative."""
        X = np.asarray(X, dtype=float)
        dX = np.asarray(dX, dtype=float)
        results = []
        for j, name in enumerate(state_names):
            res = self.evolve(X, dX[:, j], dim=X.shape[1])
            results.append(res)
        return results
