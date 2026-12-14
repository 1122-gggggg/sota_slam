"""Paired controls for the original SG experiments. Does not alter paper data.

Certified methods use the original per-configuration delta, and share audit
coins. CP applies the same count inversion as external_baselines to cells
rather than tuples of thresholds. 'Margins' exploits observed *unlabelled*
prefix sizes. Cut3 optimizes one deterministic cut per predicted slot.
"""

import argparse
import gzip
import json

from frontier import DELTA, GRID, counts, intervals, opt, out
from external_baselines import cp_lower_vec, cp_upper_vec
from review_pools import load_pool
import numpy as np
from scipy.optimize import linprog

REVIEW = out / "review"
REV_FRACS = (0.01, 0.02, 0.05, 0.10, 0.15, 0.20, 0.35, 0.50)


def cp_box(a, n, p, delta=DELTA):
    """Bonferroni over 16 streams, two tails, and 201 cuts on cell streams only."""
    m = a.shape[2] - 1
    eta = delta / (2 * (a.shape[0] * a.shape[1] + len(n)))
    vals, inv = np.unique(a[:, :, :-1].ravel(), return_inverse=True)
    lo, hi = np.zeros_like(a), np.zeros_like(a)
    lo[:, :, :-1] = cp_lower_vec(vals, p, eta / m)[inv].reshape(a[:, :, :-1].shape)
    hi[:, :, :-1] = cp_upper_vec(vals, p, eta / m)[inv].reshape(a[:, :, :-1].shape)
    return lo, hi, cp_lower_vec(n, p, eta), cp_upper_vec(n, p, eta)


def observed_prefixes(z, q):
    """Known totals on remaining queries. Never takes a ground-truth label."""
    hist = np.zeros((3, len(GRID)))
    b = np.searchsorted(GRID, q, side="right") - 1
    np.add.at(hist, (z, b), 1)
    return hist[:, ::-1].cumsum(1)[:, ::-1]


def tighten(box, sizes, steps=3):
    """Interval propagation using known column sums, monotonicity and totals.

    Every pass preserves every table in the original box consistent with the
    observations. No claim of finding the exact hull. Score cuts increase.
    """
    lo, hi, nl, nh = (v.astype(float, copy=True) for v in box)
    total = sizes[:, 0].sum()
    for _ in range(steps):
        lo = np.maximum(lo, sizes - (hi.sum(0) - hi))
        hi = np.minimum(hi, sizes - (lo.sum(0) - lo))
        lo[:, :, 0] = np.maximum(lo[:, :, 0], nl[:, None] - (hi[:, :, 0].sum(1)[:, None] - hi[:, :, 0]))
        hi[:, :, 0] = np.minimum(hi[:, :, 0], nh[:, None] - (lo[:, :, 0].sum(1)[:, None] - lo[:, :, 0]))
        # Both a cell and its column complement are nested as a threshold varies.
        lo = np.maximum.accumulate(lo[:, :, ::-1], axis=2)[:, :, ::-1]
        hi = np.minimum.accumulate(hi, axis=2)
        lo = sizes - np.minimum.accumulate(sizes - lo, axis=2)
        hi = sizes - np.maximum.accumulate((sizes - hi)[:, :, ::-1], axis=2)[:, :, ::-1]
        nl = np.maximum.reduce([nl, total - (nh.sum() - nh), lo[:, :, 0].sum(1)])
        nh = np.minimum.reduce([nh, total - (nl.sum() - nl), hi[:, :, 0].sum(1)])
    if np.any(lo > hi + 1e-6) or np.any(nl > nh + 1e-6):
        raise ValueError("Inconsistent intervals. No certificate.")
    return np.maximum(lo, 0), np.maximum(hi, 0), nl, nh


def cut3(box, alpha=0.1, beta=0.1, *, gain=None, preserve=False, floors=None):
    """Exact deterministic robust max-min for K=3 in O(m^2 log m).

    Fix cuts for predictions 0 and 1. The first two risk caps and the miss
    budget impose lower bounds on cut index 2. At the smallest such index,
    coverage is highest and risk constraint 2 is easiest. Check it once.
    Nonincreasing per-slot floors can replace gross coverage as the objective.
    A nonincreasing per-slot gain table can impose no loss or break ties.
    For the guarded variant, a zero optimum is a sentinel for anchor fallback.
    """
    lo, hi, nl, nh = box
    m = lo.shape[-1]
    if lo.shape != (4, 3, m) or not 0 < alpha < 1 or not 0 <= beta <= 1 or min(nh) <= 0:
        raise ValueError("Invalid three-slot problem")
    if np.any(np.diff(lo, axis=2) > 1e-6) or np.any(np.diff(hi, axis=2) > 1e-6):
        raise ValueError("Counts must be nested")
    # Avoid machine-scale reversals in propagated endpoints.
    lo = np.minimum.accumulate(lo, axis=2)
    hi = np.maximum.accumulate(hi[:, :, ::-1], axis=2)[:, :, ::-1]
    x, y = np.arange(m)[:, None], np.arange(m)[None, :]
    rho = alpha / (1.0 - alpha)
    first = []
    for i, limit in enumerate(
        [
            rho * lo[0, 0, x] - hi[0, 1, y],
            rho * lo[1, 1, y] - hi[1, 0, x],
            beta * nl[3] - hi[3, 0, x] - hi[3, 1, y],
        ]
    ):
        first.append(np.searchsorted(-hi[[0, 1, 3][i], 2], -limit - 1e-10))
    z = np.maximum.reduce(first)
    ok = z < m
    z = np.minimum(z, m - 1)
    ok &= hi[2, 0, x] + hi[2, 1, y] <= rho * lo[2, 2, z] + 1e-10
    if floors is not None:
        if floors.shape != (3, m) or np.any(np.diff(floors, axis=1) > 1e-7):
            raise ValueError("Nonincreasing per-slot objective required")
        v = np.minimum(np.minimum(floors[0, x], floors[1, y]), floors[2, z])
    else:
        v = np.minimum.reduce([(lo[i, 0, x] + lo[i, 1, y] + lo[i, 2, z]) / nh[i] for i in range(3)])
    if gain is not None:
        if gain.shape != (3, m) or np.any(np.diff(gain, axis=1) > 1e-7):
            raise ValueError("Nonincreasing slot gains required")
        surplus = gain[0, x] + gain[1, y] + gain[2, z]
        if preserve:
            ok &= surplus >= 0
        v = np.where(ok, v, -1.0)
        ok &= v == v.max()
        ok &= surplus == np.where(ok, surplus, -np.inf).max()
    elif preserve:
        raise ValueError("No-loss constraint needs a gain table")
    v = np.where(ok, v, -1.0)
    a, b = np.unravel_index(np.argmax(v), v.shape)
    ids = [a, b, z[a, b]] if v[a, b] > 0 else [m - 1] * 3
    return np.eye(m)[ids], max(0.0, float(v[a, b]))


def policies(box, include_cut=True, alpha=0.1, beta=0.1):
    shared = opt(box, True, alpha, beta)
    hits = (box[0][:3] * shared[0][None]).sum()
    result = {
        "shared": shared,
        "matched": opt(box, False, alpha, beta, min_hits=hits),
        "separate": opt(box, False, alpha, beta),
    }
    if include_cut:
        result["cut3"] = cut3(box, alpha, beta)
        if result["cut3"][1] > result["separate"][1] + 1e-7:
            raise AssertionError("LP must contain the deterministic policies")
    return result


def refine_average(box, optimum, alpha=0.1, beta=0.1):
    """Maximize the certified in-list count at the optimal certified floor.

    "optimum" is the separate inner LP value. A tiny numerical tolerance
    resolves degeneracy without selecting solutions by remainder performance.
    """
    lo, hi, nl, nh = box
    idx = np.arange(3)
    m = lo.shape[-1]
    gain = lo[:3].reshape(3, -1)
    risk = (1.0 - alpha) * hi[:3].copy()
    risk[idx, idx] = -alpha * lo[idx, idx]
    A = np.vstack([-gain / nh[:3, None], risk.reshape(3, -1) / nh[:3, None], hi[3].ravel() / nh[3]])
    b = np.r_[np.full(3, -max(0.0, optimum - 1e-9)), np.zeros(3), beta * nl[3] / nh[3]]
    res = linprog(
        -gain.sum(0) / nh[:3].sum(),
        A_ub=A,
        b_ub=b,
        A_eq=np.kron(np.eye(3), np.ones((1, m))),
        b_eq=np.ones(3),
        bounds=(0.0, 1.0),
        method="highs",
        options={"primal_feasibility_tolerance": 1e-9},
    )
    if not res.success or (A @ res.x - b).max() > 1e-7:
        raise ValueError(res.message)
    v = (gain @ res.x / nh[:3]).min()
    if abs(v - optimum) > 1e-7:
        raise ValueError("Unexpected change in certified floor")
    return res.x.reshape(3, m), max(0.0, float(v))


def measure(T, N, lower, alpha=0.1, beta=0.1):
    """Expected over acceptance randomization. Undefined risks stay null."""
    c = T.sum(axis=1)
    selected = c[:3]
    correct = np.diag(T[:3])
    errors = selected - correct
    risk = np.divide(errors, selected, out=np.zeros(3), where=selected > 1e-8)
    coverage = selected / N[:3]
    worst = float(coverage.min())
    return dict(
        lower=float(lower),
        mincov=worst,
        avg=float(selected.sum() / N[:3].sum()),
        mincorrect=float((correct / N[:3]).min()),
        null=float(c[3] / N[3]),
        risk=float(risk.max()) if min(selected) > 1e-8 else None,
        totalerr=float(1 - correct.sum() / c.sum()) if c.sum() > 1e-8 else None,
        fail=bool(np.any(errors > alpha * selected + 1e-7) or c[3] > beta * N[3] + 1e-7),
        lower_fail=bool(worst + 1e-7 < lower),
        empty=bool(c.sum() < 1e-8),
    )


def summarize(rows, group, fields):
    """Means across paired draws. Preserve missing-value denominators."""
    buckets = {}
    for r in rows:
        buckets.setdefault(tuple(r[k] for k in group), []).append(r)
    result = []
    for key, seq in sorted(buckets.items()):
        summary = dict(zip(group, key))
        summary["repeats"] = len(seq)
        for field in fields:
            vals = [r[field] for r in seq if r[field] is not None]
            summary[field] = float(np.mean(vals)) if vals else None
            if len(vals) != len(seq):
                summary[field + "_defined"] = len(vals)
        for fld in ("fail", "lower_fail", "empty"):
            summary[fld] = sum(r[fld] for r in seq)
        result.append(summary)
    return result


def write_json(filename, data):
    REVIEW.mkdir(parents=True, exist_ok=True)
    if filename.endswith("_splits.json"):
        raw = json.dumps(data, separators=(",", ":"), allow_nan=False).encode()
        (REVIEW / (filename + ".gz")).write_bytes(gzip.compress(raw, mtime=0))
    else:
        (REVIEW / filename).write_text(json.dumps(data, indent=1, allow_nan=False) + "\n", encoding="utf8")


def legacy():
    """Summarize claim sensitivity from the original split-level files, not rounded averages."""
    records = json.loads((out / "external_baselines.json").read_text())
    all_stats = []
    for ds, tau in (("M", 0.25), ("E", 0.495)):
        sub = [r for r in records if r["scorer"] == "SG" and r["target"] == ds]
        for method, p in sorted({(r["method"], r["audit"]) for r in sub}):
            seq = [r for r in sub if r["method"] == method and r["audit"] == p]
            v = np.array([r["lower"] for r in seq])
            all_stats.append(
                dict(
                    ds=ds,
                    method=method,
                    p=p,
                    target=tau,
                    mean=float(v.mean()),
                    reached=int((v >= tau).sum()),
                    repeats=len(seq),
                    minimum=float(v.min()),
                    max_risk=max(r["risk"] for r in seq) if v.max() > 0 else None,
                    max_gap=max(r["risk_gap"] for r in seq) if v.max() > 0 else None,
                    fail=sum(r["violated"] for r in seq),
                )
            )
    write_json("target_check.json", all_stats)
    return all_stats


def run(repeats=20):
    old = legacy()
    rows = []
    for ds in "ME":
        pool = load_pool(ds, native=False)
        valid = pool["eligible"]
        y, score = pool["label"][valid], pool["sg"][valid]
        z, q = score.argmax(1), score.max(1)
        full, N = counts(y, z, q)
        for p in REV_FRACS:
            for j in range(repeats):
                take = np.random.default_rng(41100 + j).random(len(y)) < p
                a, n = counts(y[take], z[take], q[take])
                sizes = observed_prefixes(z[~take], q[~take])
                prefix = intervals(a, n, p, "prefix")
                exact = cp_box(a, n, p)
                for name, box in [
                    ("prefix", prefix),
                    ("cp", exact),
                    ("prefix+margins", tighten(prefix, sizes)),
                    ("cp+margins", tighten(exact, sizes)),
                ]:
                    rules = policies(box, include_cut=True)
                    for rule, (w, lower) in rules.items():
                        T = ((full - a) * w[None]).sum(2)
                        met = measure(T, N - n, lower)
                        rows.append(dict(ds=ds, p=p, seed=j, bound=name, rule=rule, **met))
            print(ds, p, "finished", flush=True)
    summary = summarize(
        rows,
        ["ds", "p", "bound", "rule"],
        ["lower", "mincov", "mincorrect", "avg", "risk", "null", "totalerr"],
    )
    for r in summary:
        subset = [a for a in rows if all(r[k] == a[k] for k in ("ds", "p", "bound", "rule"))]
        tau = 0.25 if r["ds"] == "M" else 0.495
        r["reached"] = sum(a["lower"] >= tau for a in subset)
        if (r["bound"], r["rule"]) == ("prefix", "separate") and repeats == 20 and r["p"] >= 0.1:
            prev = next(
                a for a in old if a["ds"] == r["ds"] and a["p"] == r["p"] and a["method"] == "Ours-Slotwise"
            )
            np.testing.assert_allclose(r["lower"], prev["mean"], atol=1e-11)
            assert r["reached"] == prev["reached"]
    write_json("controls.json", summary)
    return rows


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--save-splits", action="store_true")
    args = parser.parse_args()
    results = run()
    if args.save_splits:
        write_json("controls_splits.json", results)
