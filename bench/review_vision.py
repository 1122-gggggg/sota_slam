"""Full-grid follow-up on stereo proposals and native S2M2-S estimates.

The audit draws split the entire sampling grid, including attempts that
cannot return a reference. Eligibility conditions the evaluation only.
"""

import argparse
from collections import defaultdict

from review_controls import measure, policies, refine_average, summarize, write_json
from review_pools import load_pool, NATIVE, COMMIT, DIGEST
from frontier import GRID, DELTA, counts, intervals, envelope, apply
import cv2
import numpy as np
from scipy.optimize import linprog

FRACTIONS = (0.05, 0.1, 0.2, 0.5)
SEED = 76100
REPEATS = 20


def solve_lp(cov, risk, eq, rhs=None):
    cols = cov.shape[1]
    A = np.c_[np.vstack([-cov, risk]), np.r_[np.ones(len(cov)), np.zeros(len(risk))]]
    b = np.zeros(len(A)) if rhs is None else np.r_[np.zeros(len(cov)), rhs]
    res = linprog(
        np.r_[np.zeros(cols), -1.0],
        A_ub=A,
        b_ub=b,
        A_eq=np.c_[eq, np.zeros(len(eq))],
        b_eq=np.ones(len(eq)),
        bounds=(0, 1),
        method="highs",
        options={"primal_feasibility_tolerance": 1e-9},
    )
    if not res.success or (A @ res.x - b).max() > 1e-7:
        raise ValueError(res.message)
    return res.x[:-1], float(max(0.0, -res.fun))


def pooled_shared(a, n, p, alpha=0.1, beta=0.1):
    """Stronger shared comparator. Pool by error before bounding (14 streams)."""
    diag = a[np.arange(3), np.arange(3)]
    total = a.sum(axis=1)
    lo_all = envelope(total[:3], p)[0]
    lo_diag = envelope(diag, p)[0]
    hi_wrong = envelope(total[:3] - diag, p)[1]
    hi_miss = envelope(total[3:], p)[1]
    nl, nh = envelope(n, p)
    for v in (lo_all, lo_diag, hi_wrong, hi_miss):
        v[:, -1] = 0.0
    risk = ((1.0 - alpha) * hi_wrong - alpha * lo_diag) / nh[:3, None]
    weight, lower = solve_lp(
        lo_all / nh[:3, None],
        np.vstack([risk, hi_miss / nh[3]]),
        np.ones((1, len(GRID))),
        np.r_[np.zeros(3), beta * nl[3] / nh[3]],
    )
    return weight[None], lower


def relative_good(disp, gt, offset):
    # Z = f B / (d + doffs), so |Zhat / Z - 1| = |d - dhat| / (dhat + doffs).
    return (disp + offset > 0) & (gt + offset > 0) & (np.abs(disp - gt) <= 0.05 * (disp + offset))


def bands(d, reference, pair):
    """Boundaries depend only on predictions on the full grid (far to near)."""
    z = np.zeros(len(d), dtype=int)
    y = np.zeros_like(z)
    for g in np.unique(pair):
        use = pair == g
        bins = np.quantile(d[use], [1 / 3, 2 / 3])
        z[use] = np.searchsorted(bins, d[use], side="right")
        y[use] = np.searchsorted(bins, reference[use], side="right")
    return y, z


def cross_scale(pool):
    """Exploratory, no labels. Interpolate at (x/2,y/2) to align pyrDown centers."""
    d2 = np.empty_like(pool["disp"])
    for i, name in enumerate(pool["names"]):
        mask = pool["pair"] == i
        x, y = (pool[k][mask].astype(np.float32) / 2.0 for k in ("x", "y"))
        with np.load(NATIVE / "coarse" / f"{name}.npz") as saved:
            if str(saved["revision"]) != COMMIT or str(saved["model"]) != DIGEST:
                raise ValueError(name)
            d2[mask] = (
                2
                * cv2.remap(
                    saved["disp"], x[:, None], y[:, None], cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE
                ).ravel()
            )
    d = pool["disp"]
    conf = np.clip(pool["conf"], 0, 1) * np.clip(pool["visible"], 0, 1)
    return conf / (1 + (np.abs(d - d2) + 0.25) / np.maximum(d + pool["offset"], 1.0e-8))


def scene_counts(pair, mask, values, n):
    return np.bincount(pair[mask], weights=values[mask], minlength=n)


def outcome_geometry(pool, accept, rem, ok_depth, ok_pixel):
    good = rem & pool["eligible"]
    outside = rem & ~pool["eligible"]
    edge = good & pool["edge"]
    return dict(
        depth_yield=float((accept[good] * ok_depth[good]).mean()),
        edge_yield=float((accept[edge] * ok_pixel[edge]).mean()) if edge.any() else None,
        pixel_yield=float((accept[good] * ok_pixel[good]).mean()),
        outside_accept=float(accept[outside].mean()) if outside.any() else None,
    )


def scorer(pool, method):
    if method == "SG":
        return pool["sg"].argmax(1), pool["sg"].max(1)
    if method == "S2-nearest":
        diff = np.abs(pool["p"] - pool["disp"][:, None])
        return diff.argmin(1), np.clip(pool["conf"], 0, 1) / (1.0 + diff.min(1))
    raise ValueError(method)


def proposal_runs(ds, pool, method, fractions=FRACTIONS, repeats=REPEATS):
    """Use only audited labels to set the rule, then score on the remainder."""
    y = pool["label"]
    z, q = scorer(pool, method)
    selected_disp = pool["p"][np.arange(len(z)), z]
    right_pixel = y == z
    right_depth = relative_good(selected_disp, pool["truth"], pool["offset"])
    eligible = pool["eligible"]
    total, N = counts(y[eligible], z[eligible], q[eligible])
    rows = []
    by_pair = defaultdict(list)
    ng = len(pool["names"])
    for seed in range(SEED, SEED + repeats):
        coins = np.random.default_rng(seed).random(len(y))
        for p in fractions:
            rem = coins >= p
            take = ~rem & eligible
            a, n = counts(y[take], z[take], q[take])
            box = intervals(a, n, p, "prefix")
            rules = policies(box)
            rules["lex"] = refine_average(box, rules["separate"][1])
            rules["pooled"] = pooled_shared(a, n, p)
            for name, (w, lower) in rules.items():
                met = measure(((total - a) * w[None]).sum(2), N - n, lower)
                accept = apply((GRID, w.cumsum(1), lower), q, z)
                geom = outcome_geometry(pool, accept, rem, right_depth, right_pixel)
                np.testing.assert_allclose(
                    geom["pixel_yield"],
                    np.trace(((total - a) * w[None]).sum(2)) / (N - n).sum(),
                    rtol=0,
                    atol=1e-8,
                )
                rows.append(
                    dict(
                        ds=ds,
                        method=method,
                        p=p,
                        rule=name,
                        seed=seed,
                        attempted=int((~rem).sum()),
                        observed=int(n.sum()),
                        **met,
                        **geom,
                    )
                )
                if p == 0.1:
                    vis = rem & eligible
                    good = scene_counts(pool["pair"], vis & right_depth, accept, ng)
                    miss = scene_counts(pool["pair"], vis & (y == 3), accept, ng)
                    den = np.bincount(pool["pair"][vis], minlength=ng)
                    nmiss = np.bincount(pool["pair"][vis & (y == 3)], minlength=ng)
                    by_pair[name].append(np.stack([good, den, miss, nmiss], axis=1))
    return rows, by_pair


def direct_counts(y, z, bad, bins, m):
    """For each latent band, count accepted and erroneous, by predicted band and pooled."""
    if np.any((y < 0) | (y > 2)) or np.any((z < 0) | (z > 2)):
        raise ValueError("Invalid band")
    cell = (3 * y + z) * m + bins
    all_hist = np.bincount(cell, minlength=9 * m).reshape(3, 3, m)
    bad_hist = np.bincount(cell[bad], minlength=9 * m).reshape(3, 3, m)
    hist = np.stack([all_hist, bad_hist])
    hist = np.concatenate([hist.sum(2, keepdims=True), hist], axis=2)
    return hist[..., ::-1].cumsum(-1)[..., ::-1], np.bincount(y, minlength=3)


def direct_box(a, n, p):
    # 2 x 3 x (3 + 1) nested streams for all / erroneous, plus 3 band totals.
    # envelope charges for 16 streams internally. Rescale for exactly 27.
    delta = DELTA * 16 / 27
    lower = envelope(a[0], p, delta=delta)[0]
    upper_bad = envelope(a[1], p, delta=delta)[1]
    nl, nh = envelope(n, p, delta=delta)
    lower[:, :, -1] = upper_bad[:, :, -1] = 0.0
    return lower, upper_bad, nl, nh


def direct_opt(box, shared, alpha):
    """A common mixture component plus optional jumps conditional on predicted band.

    This redundant parameterization lets the separate LP copy the tighter pooled
    shared certificate. Each predicted band has total mass one. Pooled accept-all
    has coverage exactly one even without knowing the band sizes.
    """
    lo, bad_hi, nl, nh = box
    if np.any(nh <= 0):
        raise ValueError("Missing true band")
    m = lo.shape[-1]
    g = 1 if shared else 4
    cov = lo[:, :g].reshape(3, -1) / nh[:, None]
    risk = (bad_hi[:, :g] - alpha * lo[:, :g]).reshape(3, -1) / nh[:, None]
    cov[:, 0] = 1.0
    risk[:, 0] = (bad_hi[:, 0, 0] - alpha * nl) / nh
    eq = np.ones((1, m)) if shared else np.c_[np.ones((3, m)), np.kron(np.eye(3), np.ones((1, m)))]
    w, lower = solve_lp(cov, risk, eq)
    w = w.reshape(g, m)
    return (w if shared else w[:1] + w[1:]), lower


def direct_runs(ds, pool, name, scores, fractions=FRACTIONS, repeats=REPEATS):
    # The cuts are frozen *before* the audit. Include all ties as a group.
    cuts = np.r_[np.unique(np.r_[0.0, np.quantile(scores, np.linspace(0.0, 1.0, 201))]), np.inf]
    bins = np.searchsorted(cuts, scores, side="right") - 1
    eligible = pool["eligible"]
    new_d = pool["disp"]
    y, z = bands(new_d, pool["truth"], pool["pair"])
    bad = ~relative_good(new_d, pool["truth"], pool["offset"])
    good_pix = np.abs(new_d - pool["truth"]) <= 1.0

    def count(mask):
        return direct_counts(y[mask], z[mask], bad[mask], bins[mask], len(cuts))

    all_counts, N = count(eligible)
    rows = []
    for seed in range(SEED, SEED + repeats):
        coins = np.random.default_rng(seed).random(len(y))
        for p in fractions:
            rem = coins >= p
            take = ~rem & eligible
            a, n = count(take)
            box = direct_box(a, n, p)
            left, nr = all_counts - a, N - n
            for alpha in (0.05, 0.10):
                previous = 0.0
                for shared in (True, False):
                    w, lower = direct_opt(box, shared, alpha)
                    if lower < previous - 1e-7:
                        raise AssertionError("The separate family contains the pooled policy")
                    previous = lower
                    # Remainder labels enter only for evaluation and the oracle.
                    oracle = direct_opt((left[0], left[1], nr, nr), shared, alpha)[1]
                    c, e = (left[:, :, 1:] * w[None, None]).sum((2, 3))
                    cov = c / nr
                    risk = np.divide(e, c, out=np.zeros_like(c), where=c > 1e-8)
                    accept = apply((cuts, w.cumsum(1), lower), scores, z)
                    geom = outcome_geometry(pool, accept, rem, ~bad, good_pix)
                    np.testing.assert_allclose(geom["depth_yield"], (c - e).sum() / nr.sum(), atol=1e-8)
                    rows.append(
                        dict(
                            ds=ds,
                            method=name,
                            p=p,
                            seed=seed,
                            alpha=alpha,
                            rule="shared" if shared else "separate",
                            grid=len(cuts),
                            lower=lower,
                            mincov=float(cov.min()),
                            avg=float(c.sum() / nr.sum()),
                            oracle=oracle,
                            risk=float(risk.max()) if min(c) > 1e-8 else None,
                            totalerr=float(e.sum() / c.sum()) if c.sum() > 1e-8 else None,
                            mincorrect=float(((c - e) / nr).min()),
                            empty=bool(c.sum() < 1e-8),
                            fail=bool(np.any(e > alpha * c + 1e-7)),
                            lower_fail=bool(cov.min() + 1e-7 < lower or lower > oracle + 1e-7),
                            **geom,
                        )
                    )
    return rows


def contrasts(rows, group, methods):
    buckets = defaultdict(dict)
    for row in rows:
        buckets[tuple(row[k] for k in group)].setdefault(row["rule"], {})[row["seed"]] = row
    results = []
    for key, b in sorted(buckets.items()):
        for ref, new in methods:
            assert set(b[ref]) == set(b[new])
            entry = dict(zip(group, key))
            entry.update(reference=ref, contender=new)
            for metric in ("mincov", "avg", "mincorrect", "edge_yield", "depth_yield", "pixel_yield"):
                delta = np.array([b[new][s][metric] - b[ref][s][metric] for s in b[new]])
                entry[metric] = dict(
                    mean=float(delta.mean()),
                    sd=float(delta.std(ddof=1)),
                    wins=int((delta > 1e-7).sum()),
                    losses=int((delta < -1e-7).sum()),
                )
            results.append(entry)
    return results


def main(coarse=True, save=False):
    proposal, direct, pair_records, meta = [], [], [], []
    for ds in "MEH":
        pool = load_pool(ds)
        valid = pool["eligible"]
        conf = np.clip(pool["conf"], 0.0, 1.0)
        good = relative_good(pool["disp"], pool["truth"], pool["offset"])
        y, _ = bands(pool["disp"], pool["truth"], pool["pair"])
        before = [float(1.0 - good[valid & (y == i)].mean()) for i in range(3)]
        meta.append(
            dict(
                ds=ds,
                pairs=len(pool["names"]),
                scenes=len(set(pool["groups"])),
                grid=len(valid),
                eligible=int(valid.sum()),
                slots=np.bincount(pool["label"][valid], minlength=4).tolist(),
                edge=int((valid & pool["edge"]).sum()),
                raw_clipped_one=float((conf == 1.0).mean()),
                native_bands=np.bincount(y[valid]).tolist(),
                native_band_errors=before,
                native_abs_1px=float((np.abs(pool["disp"][valid] - pool["truth"][valid]) > 1).mean()),
                native_rel_5pct=float(1.0 - good[valid].mean()),
            )
        )
        for method in ("SG", "S2-nearest"):
            rec, grouped = proposal_runs(ds, pool, method)
            proposal.extend(rec)
            for rule, arr in grouped.items():
                stats = np.sum(arr, axis=0)
                for j, (good_n, total_n, err, miss_n) in enumerate(stats):
                    pair_records.append(
                        dict(
                            ds=ds,
                            method=method,
                            rule=rule,
                            pair=str(pool["names"][j]),
                            group=str(pool["groups"][j]),
                            depth_yield=good_n / total_n,
                            null=err / miss_n if miss_n else None,
                            n=int(total_n),
                            miss=int(miss_n),
                        )
                    )
            print(ds, method, "done", flush=True)
        scores = {"confidence": conf}
        if coarse:
            scores["scale"] = cross_scale(pool)
        for method, score in scores.items():
            direct.extend(direct_runs(ds, pool, method, score))
            print(ds, method, "done", flush=True)
    fields = [
        "lower",
        "mincov",
        "avg",
        "mincorrect",
        "risk",
        "totalerr",
        "edge_yield",
        "pixel_yield",
        "depth_yield",
        "outside_accept",
    ]
    group = ["ds", "method", "p"]
    write_json("pools.json", meta)
    write_json(
        "proposals.json", summarize(proposal, group + ["rule"], fields + ["null", "attempted", "observed"])
    )
    write_json("native.json", summarize(direct, group + ["alpha", "rule"], fields + ["oracle", "grid"]))
    write_json("pairs_p10.json", pair_records)
    write_json(
        "contrasts_p10.json",
        contrasts(
            [r for r in proposal if r["p"] == 0.1],
            group,
            [
                ("shared", "matched"),
                ("shared", "separate"),
                ("pooled", "separate"),
                ("cut3", "separate"),
                ("separate", "lex"),
                ("pooled", "lex"),
            ],
        )
        + contrasts([r for r in direct if r["p"] == 0.1], group + ["alpha"], [("shared", "separate")]),
    )
    if save:
        write_json("proposals_splits.json", proposal)
        write_json("native_splits.json", direct)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--no-coarse", action="store_true")
    parser.add_argument("--save-splits", action="store_true")
    args = parser.parse_args()
    main(not args.no_coarse, args.save_splits)
