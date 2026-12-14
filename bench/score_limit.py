"""Population checks for the scalar nearest-winner confidence in Sec. 4.4.

No image scores, data fitting, or Monte Carlo. See the technical note for the
proof. The LP is an independent finite-grid check, not a proof of a zero.
"""

from pathlib import Path
import json
import numpy as np
from scipy.optimize import linprog, brentq
from scipy.special import ndtr, log_ndtr
from scipy.linalg import eigvals

HERE = Path(__file__).resolve().parent
DEFAULT_GRID = np.r_[np.linspace(0, 1, 201), np.inf]


def mass(d, r, sigma):
    """P(|N(d, sigma^2)| <= r) for nonnegative d, using lower-tail differences."""
    return ndtr((r - d) / sigma) - ndtr((-r - d) / sigma)


def ratio_matrix(L, sigma=0.34, radius=0.0):
    """Off-diagonal error ratios of the most selective positive cuts.

    radius=0 gives the limiting interior ratio on the continuous score.
    The exterior cap at q=1 admits a tail at a distance of 1/2.
    """
    if int(L) != L or L < 1 or sigma <= 0 or not 0 <= radius <= 0.5:
        raise ValueError((L, sigma, radius))
    k = np.arange(-L, L + 1)
    d = np.abs(k[:, None] - k[None, :])
    if radius == 0:
        B = np.exp(-0.5 * (d / sigma) ** 2)
    else:
        B = mass(d, radius, sigma) / mass(0, radius, sigma)
    B[:, [0, -1]] = np.exp(log_ndtr(-(d[:, [0, -1]] + 0.5) / sigma) - log_ndtr(-0.5 / sigma))
    np.fill_diagonal(B, 0.0)
    return B


def threshold(L, sigma=0.34, radius=0.0):
    rho = np.max(np.abs(eigvals(ratio_matrix(L, sigma, radius))))
    return float(rho / (1 + rho))


def table(L, sigma=0.34, grid=DEFAULT_GRID):
    """Independent integration over all nearest-label confidence prefixes."""
    k = np.arange(-L, L + 1)
    d = np.abs(k[:, None] - k[None, :])
    P = mass(d[:, :, None], np.maximum(0.5 - grid, 0.0), sigma)
    # At t=0 include the whole unbounded Voronoi cell of either end.
    for j in (0, len(k) - 1):
        P[:, j] = ndtr((0.5 - d[:, j, None] - grid) / sigma)
    P[:, :, grid > 1.0] = 0.0
    return P


def grid_value(L, alpha=0.01, sigma=0.34, shared=False, grid=DEFAULT_GRID):
    P = table(L, sigma, grid)
    n, _, m = P.shape
    right = np.eye(n)[:, :, None] * P
    flatten = (lambda x: x.sum(1)) if shared else (lambda x: x.reshape(n, -1))
    cov = flatten(P)
    risk = flatten((1 - alpha) * P - right)
    g = 1 if shared else n
    res = linprog(
        np.r_[np.zeros(g * m), -1.0],
        A_ub=np.c_[np.vstack([-cov, risk]), np.r_[np.ones(n), np.zeros(n)]],
        b_ub=np.zeros(2 * n),
        A_eq=np.c_[np.kron(np.eye(g), np.ones((1, m))), np.zeros(g)],
        b_eq=np.ones(g),
        bounds=(0.0, 1.0),
        method="highs",
        options={"primal_feasibility_tolerance": 1e-10, "dual_feasibility_tolerance": 1e-10},
    )
    if not res.success:
        raise RuntimeError(res.message)
    return max(0.0, float(-res.fun))


def warped_witness(L, sigma=0.34, a=1.35, radius=0.05):
    """Thin one centered band per dilated site. Returns the exact Gaussian integrals."""
    if sigma <= 0 or a <= 1 or not 0 < 2 * radius < a:
        raise ValueError((sigma, a, radius))
    k = np.arange(-L, L + 1)
    P = mass(np.abs(k[:, None] - a * k[None, :]), radius, sigma)
    w = np.exp((a - 1.0) * k * k / (2 * sigma**2))
    c = np.min(P.diagonal() / w)
    if not np.isfinite(c) or c <= 0:
        raise ArithmeticError("For large L compute in the log domain")
    thinning = c * w / P.diagonal()
    Q = P * thinning[None, :]
    coverage = Q.sum(1)
    return dict(
        mincov=float(coverage.min()),
        risk=float((1 - Q.diagonal() / coverage).max()),
        thinning=thinning.tolist(),
        coverage=coverage.tolist(),
    )


def main():
    sigma = 0.34

    def tsum(a):
        return 1.0 + 2.0 * np.exp(-a * np.arange(1, 101) ** 2 / (2 * sigma**2)).sum()

    astar = brentq(lambda a: tsum(a) - 1 / 0.99, 1, 3)
    values = dict(
        sigma=sigma,
        alpha=0.01,
        grid_step=0.005,
        alpha_star=1 - 1 / tsum(1.0),
        a_star=astar,
        warped_a=1.35,
        warped_radius=0.05,
        pair_lower_bound=1 / (np.exp(0.5 / sigma**2) + 1),
        results=[],
    )
    for L in [1, 2, 3, 4, 5, 10, 20, 50]:
        r = dict(L=L, slots=2 * L + 1, infimum=threshold(L), grid_minimum=threshold(L, radius=0.005))
        if L <= 5:
            r.update(
                grid_value=grid_value(L), shared_value=grid_value(L, shared=True), warped=warped_witness(L)
            )
        values["results"].append(r)
        print(L, r["infimum"], r["grid_minimum"], r.get("grid_value"), r.get("warped", {}).get("mincov"))
    folder = HERE / "results" / "review"
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "score_limit.json").write_text(
        json.dumps(values, indent=1, allow_nan=False) + "\n", encoding="utf8"
    )


if __name__ == "__main__":
    main()
