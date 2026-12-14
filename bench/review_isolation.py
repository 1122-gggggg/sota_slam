"""Post-hoc decomposition holding the shared policy, objective and tail cost fixed."""

from math import floor
import numpy as np
from scipy.stats import binom
from ambiguity import hist, observations, bounds
from frontier import envelope, DELTA
from review_controls import write_json
from review_vision import SEED, REPEATS
from pooled_odds import outcome


def clean_pool_bound(donor, rare, p, alpha, ratio, delta):
    """Upper bound on the chance of acting on a perfect tied-score example.

    ratio bounds donor retention divided by rare retention from below.
    See the finite-sample converse in the note. No miss state needed here.
    """
    m = floor(alpha / (1 - alpha) * rare / ratio) + 1
    if not 1 <= m <= donor:
        raise ValueError("Need sufficiently many donor queries")
    r = np.arange(m, donor + 1)
    overlap = np.ones(len(r))
    for i in range(m):
        overlap *= (r - i) / (donor - i)
    bound = binom.cdf(r - 1, donor, 1 - p) + delta / np.maximum(overlap, 1e-300)
    j = int(bound.argmin())
    return dict(ratio=ratio, m=m, r=int(r[j]), upper=min(1.0, float(bound[j])))


def experiment(ds, k, p=0.10, alpha=0.10, beta=0.10):
    y, z, b = observations(ds, k)
    valid = y >= 0
    full, N = hist(y[valid], z[valid], b[valid], k)
    idx = np.arange(k)
    records = []
    for seed in range(SEED, SEED + REPEATS):
        take = (np.random.default_rng(seed).random(len(y)) < p) & valid
        a, n = hist(y[take], z[take], b[take], k)
        lo, hi, nl, nh = bounds(a, n, p)
        d = lo[idx, idx]
        u = hi.copy()
        u[idx, idx] = 0.0
        separate = u.sum(1)
        pooled = envelope(
            np.vstack([a[:k].sum(1) - a[idx, idx], a[k].sum(0)]), p, DELTA * 16 / (k + 1) ** 2
        )[1]
        pooled[:, -1] = 0.0
        # Each comparison has its own marginal confidence level. Same cost per stream.
        for label, errors, miss in [
            ("cells", separate[:k], separate[k]),
            ("errors", pooled[:k], separate[k]),
            ("miss", separate[:k], pooled[k]),
            ("both", pooled[:k], pooled[k]),
        ]:
            ok = ((1 - alpha) * errors <= alpha * d).all(0)
            scale = np.minimum(1.0, beta * nl[k] / np.maximum(miss, 1e-30))
            floor = (d / nh[:k, None]).min(0) * scale * ok
            t = int(floor.argmax()) if max(floor) > 0 else len(floor) - 1
            c = (full - a)[:, :, t] * scale[t]
            stats = outcome(c, N - n, floor[t], alpha, beta)
            records.append(dict(ds=ds, k=k, p=p, seed=seed, method=label, **stats))
    result = []
    for label in ("cells", "errors", "miss", "both"):
        group = [r for r in records if r["method"] == label]
        r = dict(
            ds=ds,
            k=k,
            p=p,
            method=label,
            repeats=len(group),
            positive=sum(g["lower"] > 1e-8 for g in group),
            fail=sum(g["fail"] for g in group),
            lower_fail=sum(g["lower_fail"] for g in group),
        )
        for key in ("mincorrect", "mincov", "lower", "pixel_yield", "null"):
            r[key] = float(np.mean([g[key] for g in group]))
        result.append(r)
    print(
        ds,
        k,
        "W% cells / errors / miss / both",
        *[round(r["mincorrect"] * 100, 2) for r in result],
        flush=True,
    )
    return records, result


if __name__ == "__main__":
    args = dict(donor=42121, rare=187, p=0.1, alpha=0.1, delta=DELTA)
    write_json(
        "converse.json",
        dict(**args, bounds=[clean_pool_bound(ratio=w, **args) for w in (1.0, 0.5, 0.45, 0.4)]),
    )
    rows, summary = [], []
    for dataset in "MEHT":
        for size in (3, 5, 7):
            draws, avg = experiment(dataset, size)
            rows.extend(draws)
            summary.extend(avg)
    write_json("isolation.json", summary)
    write_json("isolation_splits.json", rows)
