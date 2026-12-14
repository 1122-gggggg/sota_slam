"""Selective recovery of an unknown integer shift vector from correlated residuals.

Inputs are in metres. The decision is joint: return every integer, or defer.
The Gaussian guarantee requires a fixed covariance, fixed graph and known period.
"""
from dataclasses import dataclass
from math import ceil, erfc, fsum, sqrt
from statistics import NormalDist
import numpy as np


def _tail(x):
    return 0.5 * erfc(x / sqrt(2))


def aperture_stats(radius, s):
    """Scalar standard deviation s and window radius in periods. Tail beyond 9 SD."""
    if radius <= 0:
        return 0., 0.
    if radius >= .5:
        return 1., 2 * _tail(.5 / s)
    count = ceil(9 * s + .5)
    wrong = 2 * fsum(_tail((j - radius) / s) - _tail((j + radius) / s)
                     for j in range(1, count + 1))
    return 1 - 2 * _tail(radius / s) + wrong, wrong


def optimal_window(s, budget):
    """Maximize scalar coverage subject to unconditional wrong-and-commit risk."""
    if budget <= 0:
        return 0., 0.
    if 2 * _tail(.5 / s) <= budget:
        return .5, 1.
    lo, hi = 0., .5
    for _ in range(44):
        r = (lo + hi) / 2
        if aperture_stats(r, s)[1] <= budget:
            lo = r
        else:
            hi = r
    return lo, aperture_stats(lo, s)[0]


def _tree(C):
    """Prim tree, with variance of an observed difference as the edge cost."""
    v = np.diag(C)
    d = np.maximum(v[:, None] + v[None, :] - 2*C, 0.)
    parent = np.zeros(len(C), dtype=int)
    best = d[0].copy()
    best[0] = np.inf
    seen = np.zeros(len(C), dtype=bool)
    seen[0] = True
    edges = []
    for _ in range(len(C) - 1):
        j = int(np.argmin(best))
        edges.append((int(parent[j]), j, sqrt(best[j])))
        seen[j] = True
        best[j] = np.inf
        update = (~seen) & (d[j] < best)
        parent[update], best[update] = j, d[j, update]
    return edges


@dataclass
class Rule:
    period: float
    weights: np.ndarray
    edges: list
    radius: float
    common_sd: float
    tree_risk: float
    oracle_coverage: float
    coverage_floor: float

    def decide(self, residuals):
        """Return integer proposals and commit mask. Discard proposals when mask is false."""
        y = np.atleast_2d(np.asarray(residuals, dtype=float)) / self.period
        if y.ndim != 2 or y.shape[1] != self.weights.size or not np.isfinite(y).all():
            raise ValueError("Expected finite residuals with one column per loop")
        relative = np.zeros(y.shape, dtype=np.int64)
        commit = np.ones(len(y), dtype=bool)
        for i, j, r in self.edges:
            d = y[:, j] - y[:, i]
            k = np.rint(d)
            relative[:, j] = relative[:, i] + k.astype(np.int64)
            commit &= np.abs(d - k) < r
        pooled = (y - relative) @ self.weights
        common = np.rint(pooled)
        commit &= np.abs(pooled - common) < self.radius
        return relative + common.astype(np.int64)[:, None], commit


def prepare(covariance, period=4., alpha=.01):
    """All design choices depend on the covariance only, never on observed residuals."""
    C = np.asarray(covariance, dtype=float)
    if not (np.isfinite(period) and period > 0 and 0 < alpha < 1):
        raise ValueError("Invalid period or joint error budget")
    if (C.ndim != 2 or not len(C) or C.shape[0] != C.shape[1]
            or not np.isfinite(C).all() or not np.allclose(C, C.T)):
        raise ValueError("Expected a finite symmetric covariance matrix")
    C = (C + C.T) / (2 * period**2)
    np.linalg.cholesky(C)
    v = np.linalg.solve(C, np.ones(len(C)))
    s = 1 / sqrt(v.sum())
    tree = _tree(C)
    risks = [2 * _tail(.5 / sd) if sd else 0. for _, _, sd in tree]
    total = fsum(risks)
    # If full rounding is unsafe, narrow windows only on risky edges.
    edges, bounds, misses = [], [], []
    for (i, j, sd), risk in zip(tree, risks):
        allowed = risk if total <= alpha/2 else min(risk, alpha/(2*len(tree)))
        r = .5 if risk <= allowed else max(0., 1 + sd * NormalDist().inv_cdf(allowed / 2))
        edges.append((i, j, r))
        bounds.append(allowed if r > 0 else 0.)
        misses.append(2 * _tail(r / sd) if sd else 0.)
    rho = fsum(bounds)
    # Reserve more than the omitted Gaussian tails for floating point roundoff.
    radius, c = optimal_window(s, alpha - rho - 1e-13)
    _, oracle = optimal_window(s, alpha)
    return Rule(period, v / v.sum(), edges, radius, s, rho, oracle,
                max(0., 1 - fsum(misses)) * c)
