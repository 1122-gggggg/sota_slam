"""Risk required to keep *all* states alive for finite threshold families.

This is the infimum budget for positive minimum coverage. It is not the
risk for useful coverage. See review/technical_note.tex for the argument.
"""

import argparse
import numpy as np
from scipy.linalg import eig, eigvals

from review_vision import SEED, REPEATS, solve_lp, load_pool
from review_controls import write_json
from review_pools import POOLS
from frontier import DELTA, GRID, envelope


def columns(diagonal_source, error_source):
    k = diagonal_source.shape[1]
    choices = []
    for j in range(k):
        valid = diagonal_source[j, j] > 0
        col = error_source[:k, j][:, valid] / diagonal_source[j, j, valid]
        col[j] = 0.0
        choices.append(col)
    return choices


def spectral_bounds(choices, tol=1e-9):
    """Primal/dual bracket. An empty column family returns the sentinel (1,1).

    Choose a column minimizing each left-vector product. Any selected matrix
    upper-bounds the optimum by its spectral radius. For any nonnegative
    nonzero y and all columns b_j, y^T b_j >= lambda y_j is a lower bound.
    Regularization suggests directions only. Bounds use the original entries.
    """
    k = len(choices)
    if any(a.shape[1] == 0 for a in choices):
        return 1.0, 1.0
    if any(a.shape[0] != k or a.min() < 0 for a in choices):
        raise ValueError("Nonnegative columns of size K required")
    y = np.ones(k)
    lo, hi = 0.0, np.inf
    for epsilon in (0.0, 1e-10, 1e-6):
        visited = set()
        for _ in range(100):
            dot = [y @ b for b in choices]
            ids = tuple(int(a.argmin()) for a in dot)
            lo = max(lo, min(dot[j][ids[j]] / y[j] for j in range(k) if y[j] > 0))
            if ids in visited:
                break
            visited.add(ids)
            B = np.column_stack([b[:, j] for b, j in zip(choices, ids)])
            hi = min(hi, float(max(np.abs(eigvals(B)))))
            if hi - lo <= tol * (1 + hi):
                break
            vals, vectors = eig(B.T + epsilon)
            y = np.abs(vectors[:, vals.real.argmax()])
            y[y < 1e-13 * y.max()] = 0.0
        if hi - lo <= tol * (1 + hi):
            break
    if lo > hi + 1e-7:
        raise ArithmeticError((lo, hi))
    return float(lo / (1 + lo)), float(hi / (1 + hi))


def hist(y, z, b, k):
    m = len(GRID)
    indices = (k * y + z) * m + b
    h = np.bincount(indices, minlength=(k + 1) * k * m).reshape(k + 1, k, m)
    return h[:, :, ::-1].cumsum(2)[:, :, ::-1].astype(float), np.bincount(y, minlength=k + 1)


def bounds(a, n, p):
    k = a.shape[1]
    delta = DELTA * 16 / (k + 1) ** 2
    lo, hi = envelope(a, p, delta)
    nl, nh = envelope(n, p, delta)
    lo[:, :, -1] = hi[:, :, -1] = 0.0
    return lo, hi, nl, nh


def mix(box, alpha, beta=0.1, shared=False):
    lo, hi, nl, nh = box
    k, m = hi.shape[1:]
    idx = np.arange(k)

    def flat(x):
        return x.sum(1) if shared else x.reshape(len(x), -1)

    risk = (1.0 - alpha) * hi[:k].copy()
    risk[idx, idx] = -alpha * lo[idx, idx]
    cov = flat(lo[:k]) / nh[:k, None]
    risk = np.vstack([flat(risk) / nh[:k, None], flat(hi[k:]) / nh[k]])
    g = 1 if shared else k
    sol, v = solve_lp(
        cov, risk, np.kron(np.eye(g), np.ones((1, m))), np.r_[np.zeros(k), beta * nl[k] / nh[k]]
    )
    return sol.reshape(g, m), v


def observations(ds, k):
    data = load_pool(ds)
    common = data["x"] >= 50
    peaks = np.sort(np.load(POOLS / f"{ds}_peaks.npy")[:, :k].astype(float), axis=1)
    valid = data["eligible"][common]
    ref = data["truth"][common]
    delta = np.abs(peaks - ref[:, None])
    y = np.where(delta.min(1) <= 1.0, delta.argmin(1), k)
    y[~valid] = -1
    dist = np.abs(peaks - data["disp"][common, None])
    z = dist.argmin(1)
    q = np.clip(data["conf"][common], 0.0, 1.0) / (1.0 + dist.min(1))
    b = np.searchsorted(GRID, q, side="right") - 1
    return y, z, b


def run(ds, k, repeats=REPEATS, fractions=(0.1, 0.5)):
    y, z, b = observations(ds, k)
    valid = y >= 0

    def count(mask):
        return hist(y[mask], z[mask], b[mask], k)

    total, N = count(valid)
    if min(N) <= 0:
        raise ValueError("Unrepresented state")
    records = []
    for seed in range(SEED, SEED + repeats):
        coins = np.random.default_rng(seed).random(len(y))
        for p in fractions:
            a, n = count((coins < p) & valid)
            box = bounds(a, n, p)
            T, sizes = total - a, N - n
            if min(sizes) == 0 or box[2][-1] <= 0:
                raise ValueError("Cannot apply positive-coverage test")
            oracle = T, T, sizes, sizes
            r = dict(ds=ds, k=k, seed=seed, p=p)
            for tag, (lower, upper) in (
                ("inner", box[:2]),
                ("oracle", (T, T)),
                ("outer", (box[1], box[0])),
            ):
                bound_low, bound_high = spectral_bounds(columns(lower, upper))
                r[tag + "_lo"] = bound_low
                r[tag + "_hi"] = bound_high
            r["missing_diagonal"] = bool(np.any(box[0][np.arange(k), np.arange(k), 0] <= 0))
            for alpha in (0.01, 0.1):
                w, v = mix(box, alpha)
                _, v_star = mix(oracle, alpha)
                _, v_shared = mix(oracle, alpha, shared=True)
                assigned = (T * w[None]).sum(2)
                c = assigned.sum(1)
                mincov = float(np.min(c[:-1] / sizes[:-1]))
                bad = (
                    np.any((1.0 - alpha) * c[:-1] > np.diag(assigned[:k]) + 1e-6)
                    or c[-1] > 0.1 * sizes[-1] + 1e-6
                )
                for tag, value in [("inner", v), ("oracle", v_star)]:
                    if (alpha < r[tag + "_lo"] - 1e-6 and value > 1e-7) or (
                        alpha > r[tag + "_hi"] + 1e-6 and value <= 1e-9
                    ):
                        raise AssertionError((tag, value, r, alpha))
                records.append(
                    dict(
                        **r,
                        alpha=alpha,
                        lower=v,
                        mincov=mincov,
                        oracle_value=v_star,
                        oracle_shared=v_shared,
                        fail=bool(bad or v > mincov + 1e-7 or v > v_star + 1e-7),
                    )
                )
    summary = []
    for p in fractions:
        for alpha in (0.01, 0.1):
            sub = [r for r in records if r["p"] == p and r["alpha"] == alpha]
            missing = sum(r["missing_diagonal"] for r in sub)
            x = dict(
                ds=ds,
                k=k,
                counts=N.tolist(),
                p=p,
                alpha=alpha,
                repeats=len(sub),
                positive=sum(r["lower"] > 1e-8 for r in sub),
                missing=missing,
                fail=sum(r["fail"] for r in sub),
            )
            for tag in ("inner", "oracle", "outer"):
                valid_rows = [r for r in sub if tag != "inner" or not r["missing_diagonal"]]
                for suffix in ("_lo", "_hi"):
                    x[tag + suffix] = (
                        float(np.mean([r[tag + suffix] for r in valid_rows])) if valid_rows else None
                    )
                x[tag + "_max_gap"] = max(r[tag + "_hi"] - r[tag + "_lo"] for r in sub)
            for fld in ("lower", "mincov", "oracle_value", "oracle_shared"):
                x[fld] = float(np.mean([r[fld] for r in sub]))
            summary.append(x)
            print(
                ds,
                k,
                p,
                alpha,
                "positive",
                x["positive"],
                "missing",
                missing,
                "floors",
                x["inner_hi"],
                x["oracle_hi"],
                "V",
                x["lower"],
                x["oracle_value"],
                flush=True,
            )
    return summary, records


def main(save=False):
    summary, rows = [], []
    for d in "MEH":
        for k in (3, 5, 7):
            s, r = run(d, k)
            summary.extend(s)
            rows.extend(r)
    write_json("ambiguity.json", summary)
    if save:
        write_json("ambiguity_splits.json", rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--save-splits", action="store_true")
    main(parser.parse_args().save_splits)
