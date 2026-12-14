"""Rank-one Gaussian integer inference. Public inputs are in metres.
No dependence on ground truth, graph metadata, or the number of zero shifts.
"""
from math import ceil, log, pi, sqrt
import numpy as np


def _wrapped_log(x, sd, copies):
    """Evaluate log of a positive wrapped Gaussian on its nearest unit cell."""
    d = x - np.floor(x + .5)
    base = -0.5 * (d/sd)**2
    tail = np.zeros_like(base)
    for j in range(1, copies+1):
        tail += np.exp((-j*j*.5 + j*d) / sd**2)
        tail += np.exp((-j*j*.5 - j*d) / sd**2)
    return base + np.log1p(tail) - np.log(sqrt(2*pi)*sd)


class Bridge:
    """C = diag(local_sd**2) + bridge_sd**2 * 11'. All SDs strictly positive."""

    def __init__(self, local_sd, bridge_sd, period=4., tol=1e-11):
        sd = np.asarray(local_sd, dtype=float)
        if (sd.ndim != 1 or not len(sd) or not np.isfinite(sd).all() or np.any(sd <= 0)
                or not np.isfinite(bridge_sd) or bridge_sd <= 0
                or not np.isfinite(period) or period <= 0 or not 1e-14 <= tol < .01):
            raise ValueError("Invalid SD vector, bridge SD, period or tolerance")
        self.period = period
        self.sd = sd/period
        self.tau = bridge_sd/period
        self.w = 1/self.sd**2
        self.total = self.w.sum()
        self.log_const = -.5*len(sd)*log(2*pi) - np.log(self.sd).sum() - .5*log(1+self.tau**2*self.total)
        # Bound quadrature aliasing relative to the full positive lattice sum.
        precision = self.total + self.tau**-2
        n = ceil(sqrt(precision * log(8/tol)/(2*pi*pi)))
        g = np.exp(-2*pi*pi*n*n/precision)
        alias = 2*g/(1-g)
        # For |d| <= 1/2, omitted terms relative to the central term
        # are at most 2 sum_{j>K} exp(-j(j-1)/(2*s^2)).
        worst = max(self.tau, self.sd.max())
        k, omitted = 0, 1.
        while omitted > tol/2:
            k += 1
            omitted = (len(sd)+1) * 2*np.exp(-k*(k+1)/(2*worst**2)) / (-np.expm1(-(k+1)/worst**2))
        self.copies = k
        self.rel_bound = float(alias + omitted)
        self.grid = np.arange(n)/n
        self.log_bridge = _wrapped_log(self.grid, self.tau, k) - log(n)

    def _mode(self, y):
        # At a minimizing common offset, each lifted residual lies within half
        # a period of that offset. Try all cyclic cuts, best global shift per cut.
        integer = np.floor(y)
        f = y - integer
        order = np.argsort(-f, axis=1)
        u = np.take_along_axis(f, order, axis=1)
        w = self.w[order]
        mean0 = (u*w).sum(axis=1, keepdims=True)/self.total
        base2 = (w*u*u).sum(axis=1, keepdims=True)
        zero = np.zeros_like(mean0)
        mean = mean0 - np.hstack((zero, np.cumsum(w[:, :-1], axis=1)))/self.total
        norm2 = base2 + np.hstack((zero, np.cumsum((w*(1-2*u))[:, :-1], axis=1)))
        common = np.floor(mean+.5)
        cost = norm2 - self.total*mean**2 + (mean-common)**2/(self.tau**2+1/self.total)
        cut = np.argmin(cost, axis=1)
        high = np.zeros_like(f)
        np.put_along_axis(high, order, (np.arange(len(self.w)) < cut[:, None]).astype(float), axis=1)
        k = (integer + high + common[np.arange(len(y)), cut, None]).astype(np.int64)
        # Re-evaluate the selected candidate as a sum of squares.
        r = y - k
        center = (r @ self.w) / (self.total + self.tau**-2)
        energy = ((r - center[:, None])**2 @ self.w) + (center/self.tau)**2
        return k, self.log_const - .5*energy

    def _log_mass(self, y):
        # Periodize the common offset first. Integrate a product of m+1
        # one-dimensional wrapped normals. Memory is bounded by the batch size.
        a = np.broadcast_to(self.log_bridge, (len(y), len(self.grid))).copy()
        for j, s in enumerate(self.sd):
            a += _wrapped_log(y[:, j, None] - self.grid, s, self.copies)
        peak = a.max(axis=1)
        return peak + np.log(np.exp(a-peak[:, None]).sum(axis=1))

    def score(self, residuals):
        """Return whole-vector integer modes and local error scores (smaller is better)."""
        y = np.atleast_2d(np.asarray(residuals, dtype=float))/self.period
        if y.ndim != 2 or y.shape[1] != len(self.w) or not np.isfinite(y).all():
            raise ValueError("Expected finite residuals, one column per loop")
        proposals = np.empty(y.shape, dtype=np.int64)
        risk = np.empty(len(y))
        block = max(1, 65536//len(self.grid))
        for start in range(0, len(y), block):
            sl = slice(start, start+block)
            proposals[sl], log_peak = self._mode(y[sl])
            risk[sl] = np.clip(-np.expm1(log_peak - self._log_mass(y[sl])), 0., 1.)
        return proposals, risk


def coverage_band(scores, alpha=.01, delta=.05, numerical=1e-9):
    """Uniform DKW band and conservative threshold for one fixed noise model.

    Assumes independent calibration samples. Numerical allowance must cover the
    absolute score error. No correctness labels are required.
    """
    q = np.sort(np.asarray(scores, dtype=float))
    n = q.size
    if (q.ndim != 1 or not n or not np.isfinite(q).all() or np.any((q<0)|(q>1))
            or not 0 < alpha < 1 or not 0 < delta < 1 or not 0 <= numerical < alpha):
        raise ValueError("Invalid scores, risk level or band parameters")
    eps = sqrt(log(2/delta)/(2*n))
    F = np.arange(1,n+1)/n
    # H(t) = integral_0^t F(x) dx. Between observations F is constant.
    dt = np.diff(q, prepend=0.)
    prev = np.arange(n)/n
    Hlo = np.cumsum(dt * np.maximum(0., prev-eps))
    Hhi = np.cumsum(dt * np.minimum(1., prev+eps))
    # On the empirical score scale, true error <= score + numerical.
    ok = (q-alpha+numerical)*np.minimum(F+eps, 1) <= Hlo
    ok[:-1] &= q[:-1] < q[1:]
    idx = np.flatnonzero(ok)
    threshold = float(max(alpha-numerical, q[idx[-1]] if idx.size else 0.))
    safe = max(0., np.searchsorted(q, threshold, side='right')/n - eps)
    # For every t>alpha+numerical, optimal coverage <= H(t)/(t-alpha-numerical).
    valid = q > alpha+numerical
    upper = min(1., float(np.min(Hhi[valid]/(q[valid]-alpha-numerical), initial=1.)))
    # Empirical optimum for comparison only, not a certified deployment threshold.
    eligible = np.flatnonzero(np.cumsum(q) <= alpha*np.arange(1,n+1))
    plug = float((eligible[-1]+1)/n) if eligible.size else 0.
    return dict(threshold=threshold, lower=float(safe), upper=upper, estimate=plug,
                calibration_n=n, delta=delta, alpha=alpha, numerical=numerical)
