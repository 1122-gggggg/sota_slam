"""Conditional error control by sequential integer estimation in a tree basis."""
from dataclasses import dataclass
from math import ceil, erf, exp, fsum, sqrt
import numpy as np
from lattice import _tree, aperture_stats


def minimum_error(s):
    """Wrong probability at zero wrapped residual, in periods."""
    other = 2 * fsum(exp(-.5 * (j/s)**2) for j in range(1, ceil(9*s)+1))
    return other / (1 + other)


def _windows(sd, alpha):
    # Radii shrink fastest along weakly observed coordinates. Fixed before seeing data.
    def evaluate(t, fallback=False):
        radii = .5 * np.exp(-t*(sd/max(sd))**3) if fallback else np.maximum(0., .5 - t * sd**2)
        correct, conditional = 1., 1.
        for s, r in zip(sd, radii):
            if r <= 0:
                return radii, 0., 1.
            good = erf(r / (sqrt(2) * s))
            _, wrong = aperture_stats(r, s)
            correct *= good
            conditional *= good / (good + wrong)
        return radii, correct, 1 - conditional

    full = evaluate(0.)
    if full[2] <= alpha:
        return full
    lo, hi = 0., .5 / max(sd)**2
    # If this one-parameter family never certifies a decision, defer.
    best = (np.zeros_like(sd), 0., None)
    for _ in range(40):
        mid = (lo + hi) / 2
        r, p, risk = evaluate(mid)
        if risk <= alpha:
            best = r, p, risk
            hi = mid
        else:
            lo = mid
    # The affine family can shut off the weakest coordinate before the other
    # gates are narrow enough. The exponential path shrinks every gate to zero.
    if best[2] is None and 1 - np.prod([1 - minimum_error(s) for s in sd]) < alpha:
        lo, hi = 0., 30.
        for _ in range(40):
            mid = (lo + hi) / 2
            r, p, risk = evaluate(mid, fallback=True)
            if risk <= alpha and p > 0:
                best = r, p, risk
                hi = mid
            else:
                lo = mid
    return best


@dataclass
class ConditionalRule:
    period: float
    basis: np.ndarray
    inverse: np.ndarray
    factor: np.ndarray
    radii: np.ndarray
    success_floor: float
    coverage_floor: float
    risk_bound: float | None
    oracle_coverage: float

    def decide(self, residuals):
        y = np.atleast_2d(np.asarray(residuals, dtype=float))
        if y.ndim != 2 or y.shape[1] != len(self.radii) or not np.isfinite(y).all():
            raise ValueError("Invalid residual array")
        transformed = y @ self.basis.T / self.period
        innovations = np.zeros_like(transformed)
        accepted = np.ones(len(y), dtype=bool)
        for j, r in enumerate(self.radii):
            corrected = transformed[:, j] - innovations[:, :j] @ self.factor[j, :j]
            integer = np.rint(corrected)
            accepted &= np.abs(corrected - integer) < r
            innovations[:, j] = (corrected - integer) / self.factor[j, j]
            transformed[:, j] = integer
        return np.rint(transformed @ self.inverse.T).astype(np.int64), accepted


def conditional_rule(covariance, period=4., alpha=.01, tree=True):
    C = np.asarray(covariance, dtype=float)
    if (C.ndim != 2 or not len(C) or C.shape[0] != C.shape[1] or
            not np.isfinite(C).all() or not np.allclose(C, C.T)
            or not 1e-10 < alpha < 1 or not np.isfinite(period) or period <= 0):
        raise ValueError("Invalid covariance, period or conditional risk target")
    C = (C + C.T) / (2 * period**2)
    m = len(C)
    B = np.eye(m)
    if tree:
        B.fill(0.)
        for row, (i, j, _) in enumerate(_tree(C)):
            B[row, j], B[row, i] = 1., -1.
        B[-1, 0] = 1.
    L = np.linalg.cholesky(B @ C @ B.T)
    radii, floor, risk = _windows(np.diag(L), alpha - 1e-12)
    # Reveal all relative integers to an oracle. Only the common shift remains.
    s = 1 / sqrt(np.linalg.solve(C, np.ones(m)).sum())
    if minimum_error(s) >= alpha:
        upper = 0.
    elif aperture_stats(.5, s)[1] <= alpha:
        upper = 1.
    else:
        lo, hi = 0., .5
        for _ in range(44):
            mid = (lo + hi) / 2
            c, f = aperture_stats(mid, s)
            if f <= alpha * c:
                lo = mid
            else:
                hi = mid
        upper = aperture_stats(hi, s)[0]
    # If preceding integers are correct, every passing last step counts for coverage.
    coverage_floor = 0.
    if floor > 0:
        last_c, _ = aperture_stats(radii[-1], L[-1,-1])
        last_good = erf(radii[-1] / (sqrt(2) * L[-1,-1]))
        coverage_floor = floor * last_c / last_good
    return ConditionalRule(period, B, np.rint(np.linalg.inv(B)), L, radii,
                           floor, coverage_floor, risk, upper)


def bounded_bridge_rule(local_covariance, bridge_upper, period=4., alpha=.01):
    """Certify 0 <= tau <= bridge_upper for C = local_covariance + tau^2 11^T.

    local_covariance must be fixed, known and positive definite. Only the
    shared additive Gaussian translation variance may change.
    """
    C = np.asarray(local_covariance, dtype=float)
    if not np.isfinite(bridge_upper) or bridge_upper < 0:
        raise ValueError("Expected a finite, nonnegative bridge SD bound")
    np.linalg.cholesky(C)
    rule = conditional_rule(C + bridge_upper**2, period, alpha, tree=True)
    if rule.radii[-1] > 0 and rule.factor[-1, -1] > 1 - rule.radii[-1]:
        raise ValueError("The bridge SD exceeds the monotonicity range of the bound")
    return rule

def risk_floor_bounds(covariance, period=4.):
    """Bound the infimum conditional risk among equivariant full-vector decisions.

    Sum a symmetric subset for the lower bound. For the upper bound, sum each
    conditional lattice Gaussian at its maximizing center, starting at the leaf.
    """
    rule = conditional_rule(covariance, period)
    m = len(rule.radii)
    Q = np.linalg.inv(np.asarray(covariance) / period**2)
    energies = list(np.diag(Q))
    if m > 1:
        energies.append(Q.sum())
    partial = 2 * fsum(exp(-.5 * e) for e in energies)
    upper_mass = 1.
    for s in rule.factor.diagonal():
        j = ceil(9*s) + 1
        remainder = exp(-.5*(j/s)**2) / (1 - exp(-.5*(2*j+1)/s**2))
        upper_mass *= 1 + 2*(fsum(exp(-.5*(k/s)**2) for k in range(1, j)) + remainder)
    return partial / (1 + partial), 1 - 1/upper_mass
