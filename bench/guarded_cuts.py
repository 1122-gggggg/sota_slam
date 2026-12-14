"""Exploratory deterministic replacement of a data-chosen shared cut.

Certify a gain in worst correct-match recall while keeping at least as many
usable depth points as the shared cut. All selectors take only audited truth,
the scores and unlabelled remaining counts. See the technical note.
"""

from review_controls import (
    cut3,
    measure,
    observed_prefixes,
    summarize,
    write_json,
    cp_lower_vec,
    cp_upper_vec,
)
from review_vision import SEED, REPEATS, FRACTIONS, relative_good, scorer, outcome_geometry, load_pool
from frontier import DELTA, GRID, counts
import numpy as np
import argparse


def cp_both(a, p, eta):
    vals, inv = np.unique(np.asarray(a).ravel(), return_inverse=True)
    return [f(vals, p, eta)[inv].reshape(a.shape) for f in (cp_lower_vec, cp_upper_vec)]


def invert(a, remaining, p, eta):
    """Intervals for a nested stream, intersected with known support sizes."""
    low, high = cp_both(a, p, eta)
    low = np.maximum.accumulate(low[..., ::-1], axis=-1)[..., ::-1]
    high = np.minimum.accumulate(np.minimum(high, remaining), axis=-1)
    return low, high


def lower_changes(a, attempted, remaining, anchor, p, eta):
    """Lower bound on utility count change for each different threshold.

    Changes are signed counts over one contiguous band per prediction. Invert
    both utility categories, including the complement, then exploit nesting.
    All intervals are charged, though only the selected anchor is evaluated.
    """

    def band(x):
        return np.abs(x - x[..., anchor, None])

    success, failure, size = band(a), band(attempted - a), band(remaining)
    lg, ug = cp_both(success, p, eta)
    lb, ub = cp_both(failure, p, eta)
    positive = np.maximum(lg, size - ub)
    negative = -np.minimum(ug, size - lb)
    change = np.where(np.arange(a.shape[-1]) < anchor, positive, negative)
    change[..., anchor] = 0.0
    return np.maximum.accumulate(change[..., ::-1], axis=-1)[..., ::-1]


def select(a, n, attempted, remaining, depth_success, p, alpha=0.1, beta=0.1, delta=DELTA):
    """Choose a reference and three alternatives without seeing remainder labels.

    a: audited true-slot by predicted-slot threshold counts, with a miss row.
    n: audited state counts. attempted: ALL audited prediction prefixes,
    including reference-unavailable queries. remaining: ALL unaudited prefix
    sizes. depth_success: audited useful-depth prefixes by predicted slot.
    """
    m = a.shape[-1]
    if a.shape != (4, 3, m) or min(p, 1.0 - p, delta, 1.0 - delta) <= 0:
        raise ValueError("Three slots and valid audit probability and failure level are required")
    sl = np.arange(3)
    # 12 cells, 3 complements of diagonal cells, 3 pooled errors, 1 pooled miss
    # and 4 state totals. Reserve half of delta for intervals of changes.
    stream = delta / (2 * 23 * 2)
    eta = stream / (m - 1)
    interval_eta = delta / (2 * 3 * 2 * 4 * (m * (m - 1) // 2))
    lo, hi = invert(a, remaining[None], p, eta)
    diag = a[sl, sl]
    other_lo, other_hi = invert(attempted - diag, remaining, p, eta)
    lo[sl, sl] = np.maximum(lo[sl, sl], remaining - other_hi)
    hi[sl, sl] = np.minimum(hi[sl, sl], remaining - other_lo)
    lo = np.maximum.accumulate(lo[..., ::-1], axis=2)[..., ::-1]
    hi = np.minimum.accumulate(hi, axis=2)
    pooled = a.sum(1)
    pooled[:3] -= diag
    _, high_pool = invert(pooled, remaining.sum(0), p, eta)
    nl, nh = cp_both(n, p, stream)
    defer = np.full(3, m - 1, dtype=int)
    if np.any(nl <= 0) or np.any(lo > hi):
        return {key: (defer, 0.0, 0.0, 0.0) for key in ("anchor", "free", "depth", "guarded")}
    feasible = ((1.0 - alpha) * high_pool[:3] <= alpha * lo[sl, sl]).all(0) & (high_pool[3] <= beta * nl[3])
    floor = lo[sl, sl] / nh[:3, None]
    best = np.where(feasible, floor.min(0), -np.inf)
    s = int(np.argmax(best)) if best.max() > 0 else m - 1
    anchor = np.full(3, s, dtype=int)
    utility = lower_changes(depth_success, attempted, remaining, s, p, interval_eta)
    true_change = lower_changes(diag, attempted, remaining, s, p, interval_eta)
    # New recall_i - old min >= max(new recall_i - old recall_i,
    #                                    new recall_i - upper bound on old min).
    anchor_ceiling = min(1.0, float((hi[sl, sl, s] / nl[:3]).min()))
    diff = true_change / np.where(true_change >= 0, nh[:3, None], nl[:3, None])
    lift = np.maximum(diff, floor - anchor_ceiling)
    baseline = (anchor, float(best[s]), 0.0, 0.0)
    chosen = {"anchor": baseline}
    for method in ("free", "depth", "guarded"):
        guarded = method == "guarded"
        w, value = cut3(
            (lo, hi, nl, nh),
            alpha,
            beta,
            gain=utility,
            preserve=method != "free",
            floors=lift if guarded else floor,
        )
        idx = w.argmax(1)
        if value <= (0.0 if guarded else best[s]) + 1e-12:
            chosen[method] = baseline
        else:
            chosen[method] = (
                idx,
                float(floor[sl, idx].min()),
                float(lift[sl, idx].min()),
                float(utility[sl, idx].sum()),
            )
    return chosen


def run(ds, pool, method, fractions=FRACTIONS, repeats=REPEATS):
    y = pool["label"]
    eligible = pool["eligible"]
    z, q = scorer(pool, method)
    disp = pool["p"][np.arange(len(y)), z]
    usable = relative_good(disp, pool["truth"], pool["offset"]) & eligible
    total, N = counts(y[eligible], z[eligible], q[eligible])
    all_sizes = observed_prefixes(z, q)
    records = []
    for seed in range(SEED, SEED + repeats):
        coins = np.random.default_rng(seed).random(len(y))
        for p in fractions:
            cal = coins < p
            obs = cal & eligible
            a, n = counts(y[obs], z[obs], q[obs])
            attempted = observed_prefixes(z[cal], q[cal])
            b = observed_prefixes(z[cal & usable], q[cal & usable])
            rules = select(a, n, attempted, all_sizes - attempted, b, p)
            anchor_recall, anchor_depth = None, None
            for key, (ids, lower, lift, gain) in rules.items():
                T = (total - a)[:, np.arange(3), ids]
                stats = measure(T, N - n, lower)
                accept = q >= GRID[ids[z]]
                depth = int(np.sum(accept & ~cal & usable))
                if key == "anchor":
                    anchor_recall = stats["mincorrect"]
                    anchor_depth = depth
                geom = outcome_geometry(pool, accept, ~cal, usable, y == z)
                uplift = stats["mincorrect"] - anchor_recall
                depth_diff = depth - anchor_depth
                changed = bool(np.any(ids != rules["anchor"][0]))
                lower_fail = bool(
                    stats["mincorrect"] + 1e-7 < lower or uplift + 1e-7 < lift or depth_diff < gain
                )
                if key == "guarded" and changed and (lift <= 0 or gain < 0):
                    raise ArithmeticError("Invalid improvement certificate")
                stats.update(lower_fail=lower_fail)
                records.append(
                    dict(
                        ds=ds,
                        method=method,
                        p=p,
                        seed=seed,
                        rule=key,
                        cuts=ids.tolist(),
                        changed=changed,
                        cert_gain=lift,
                        actual_gain=uplift,
                        cert_depth_points=gain,
                        actual_depth_points=depth_diff,
                        depth_difference=depth_diff / (N - n).sum(),
                        **stats,
                        **geom,
                    )
                )
    return records


def main(save=False):
    records = []
    for ds in "MEH":
        pool = load_pool(ds)
        for method in ("SG", "S2-nearest"):
            records.extend(run(ds, pool, method))
            print(ds, method, "done", flush=True)
    fields = [
        "lower",
        "mincov",
        "avg",
        "mincorrect",
        "depth_yield",
        "risk",
        "null",
        "totalerr",
        "changed",
        "cert_gain",
        "actual_gain",
        "cert_depth_points",
        "actual_depth_points",
        "depth_difference",
    ]
    report = summarize(records, ["ds", "method", "p", "rule"], fields)
    write_json("guarded.json", report)
    if save:
        write_json("guarded_splits.json", records)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--save-splits", action="store_true")
    main(parser.parse_args().save_splits)
