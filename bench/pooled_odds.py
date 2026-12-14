"""One-cut, prediction-dependent retention probabilities and direct odds tests.

Each experiment uses a fixed risk budget. All thresholds and the finite menu
of profiles are covered within one pool, audit fraction and repetition.
The performance metric is expected over independent deployment coins.
"""

import argparse
from math import log
import numpy as np
from scipy.special import logsumexp

from ambiguity import observations, hist, mix, bounds
from frontier import DELTA, envelope
from review_controls import write_json, cp_lower_vec, cp_upper_vec
from review_vision import SEED, REPEATS

AUDITS = (0.02, 0.05, 0.1, 0.15, 0.2, 0.35, 0.5)
RISKS = (0.01, 0.1)


def menu(z, bins, k):
    """Use only the full unlabelled score/prediction table before any audit."""
    size = 1 + np.bincount(z[bins >= 100], minlength=k)
    rare, second = np.argsort(size, kind="stable")[:2]
    r = np.sqrt(size[rare] / size[second])
    X = np.ones((3, k))
    X[1] = r
    X[2] = np.sqrt(r)
    X[:, rare] = 1.0
    return np.unique(X, axis=0)[::-1]


def foreign_max(profile):
    """For state i, max retention among wrong predictions j != i."""
    k = profile.shape[-1]
    return (profile[..., None, :] * (1.0 - np.eye(k))).max(-1)


def test_odds(correct, wrong, p, theta):
    """Lower bound on the log mixture martingale under a violated odds target.

    theta has shape (profiles, true states), correct/wrong (states, cuts).
    The last factor uses zero wealth after the first audited error.
    """
    h = np.array([0.25, 1.0, 4.0, np.inf])[:, None, None, None]
    weights = np.array([0.15, 0.20, 0.25, 0.40])[:, None, None, None]
    g = -np.log1p(p * np.expm1(-h))
    b = np.log1p((1 - p) * (-np.expm1(-g * theta[None, :, :, None])) / p)
    cost = np.zeros((len(h), 1, *wrong.shape))
    np.multiply(h - g, wrong[None, None], out=cost, where=wrong[None, None] > 0)
    return logsumexp(np.log(weights) + b * correct[None, None] - cost, axis=0)


def prefix_counts(a, n, p, delta):
    """Use two exact single-tail inversions for totals and nested streams for cuts."""
    k = len(n) - 1
    # k lower diagonal streams, one upper miss stream and k+1 single-tail totals.
    eta = delta / (2 * k + 2)
    idx = np.arange(k)
    d = a[idx, idx]
    miss = a[k].sum(0)
    # Each of the following streams uses one tail. The existing envelope
    # spends half per side and charges for 16 streams.
    lower = envelope(d, p, 32 * eta)[0]
    upper_miss = envelope(miss, p, 32 * eta)[1]
    lower[:, -1] = upper_miss[-1] = 0.0
    nh = cp_upper_vec(n[:k], p, eta)
    nl_miss = cp_lower_vec(n[k:], p, eta)[0]
    return lower, upper_miss, nh, nl_miss


def choose_direct(a, n, p, profiles, alpha, beta=0.1, delta=DELTA):
    """Optimize the certified minimum correct recall on a finite menu."""
    k = a.shape[1]
    if (
        np.any(profiles <= 0)
        or np.any(profiles > 1)
        or profiles.shape[1] != k
        or k < 2
        or not 0 < alpha < 1
        or not 0 < p < 1
        or not 0 < delta < 1
    ):
        raise ValueError("Invalid profiles or risk parameters")
    idx = np.arange(k)
    lower, upper_miss, nh, nl_miss = prefix_counts(a, n, p, delta * 0.35)
    d = a[idx, idx]
    e = a[:k].sum(1) - d
    theta = alpha / (1.0 - alpha) * profiles / foreign_max(profiles)
    evidence = test_odds(d, e, p, theta)
    ok = (evidence >= log(k * len(profiles) / (delta * 0.65))).all(1)
    # A common thinning factor preserves all error ratios and caps miss acceptance.
    scale = np.minimum(1.0, beta * nl_miss / np.maximum(upper_miss, 1e-30))
    score = ((lower / nh[:, None])[None] * profiles[:, :, None]).min(1) * scale[None] * ok
    value = score.max()
    if value <= 0:
        return int(a.shape[-1] - 1), np.zeros(k), 0.0
    # Lexicographic tie break using only certified, query-weighted correct counts.
    tie = (profiles @ lower) * scale
    i, t = np.unravel_index(
        np.argmax(np.where((score > 0) & (score >= value - 1e-12), tie, -1.0)), score.shape
    )
    return int(t), profiles[i] * scale[t], float(score[i, t])


def choose_box(a, n, p, alpha, beta=0.1, shared=False, delta=DELTA):
    """Pooled prefix count control with the componentwise greatest feasible profile."""
    k = a.shape[1]
    # Half of the failure probability for counts, half for k pooled wrong streams.
    lower, upper_miss, nh, nl_miss = prefix_counts(a, n, p, delta * 0.5)
    idx = np.arange(k)
    errors = a[:k].sum(1) - a[idx, idx]
    upper_error = envelope(errors, p, 32 * (delta * 0.5 / k))[1]
    xi = alpha / (1.0 - alpha)
    ratio = np.divide(upper_error, lower, out=np.full_like(lower, np.inf), where=lower > 0)
    s = np.sort(ratio, axis=0)
    weak = ratio.argmax(0)
    if shared:
        feasible = s[-1] <= xi
        x = np.ones_like(ratio)
    else:
        feasible = s[-1] * s[-2] <= xi**2
        x = np.where(idx[:, None] == weak, 1.0, np.minimum(1.0, xi / s[-1]))
    scale = np.minimum(1.0, beta * nl_miss / np.maximum(upper_miss, 1e-30))
    x *= scale[None]
    v = (lower * x / nh[:, None]).min(0) * feasible
    if max(v) <= 0:
        return int(a.shape[-1] - 1), np.zeros(k), 0.0
    t = int(np.argmax(v))
    return t, x[:, t], float(v[t])


def outcome(T, N, lower, alpha, beta=0.1, correct_floor=True):
    c = T.sum(1)
    f = T[:-1].diagonal()
    e = c[:-1] - f
    mincov = float((c[:-1] / N[:-1]).min())
    correct = float((f / N[:-1]).min())
    empty = bool(c.sum() < 1e-8)
    return dict(
        lower=float(lower),
        mincov=mincov,
        mincorrect=correct,
        pixel_yield=float(f.sum() / N.sum()),
        acceptance=float(c.sum() / N.sum()),
        avg=float(c[:-1].sum() / N[:-1].sum()),
        null=float(c[-1] / N[-1]),
        risk=float((e / c[:-1]).max()) if min(c[:-1]) > 1e-8 else None,
        empty=empty,
        fail=bool(np.any(e > alpha * c[:-1] + 1e-7) or c[-1] > beta * N[-1] + 1e-7),
        lower_fail=bool((correct if correct_floor else mincov) < lower - 1e-7),
    )


def cp_box_general(a, n, p, delta=DELTA):
    eta = delta / (2 * len(n) ** 2)
    vals, inv = np.unique(a.ravel(), return_inverse=True)
    lo, hi = [
        f(vals, p, eta / (a.shape[2] - 1))[inv].reshape(a.shape) for f in (cp_lower_vec, cp_upper_vec)
    ]
    lo[:, :, -1] = hi[:, :, -1] = 0.0
    return lo, hi, cp_lower_vec(n, p, eta), cp_upper_vec(n, p, eta)


def run(ds, k, fractions=AUDITS, risks=RISKS, repeats=REPEATS, first=SEED):
    y, z, b = observations(ds, k)
    profiles = menu(z, b, k)
    valid = y >= 0
    full, N = hist(y[valid], z[valid], b[valid], k)
    rows = []
    summary = []
    for p in fractions:
        cases = []
        for seed in range(first, first + repeats):
            attempted = np.random.default_rng(seed).random(len(y)) < p
            take = attempted & valid
            a, n = hist(y[take], z[take], b[take], k)
            rem, nr = full - a, N - n
            if np.any(nr <= 0):
                raise ValueError("Evaluation requires positive remaining counts")
            guards = {"cell": bounds(a, n, p), "cp": cp_box_general(a, n, p)}
            for alpha in risks:
                header = dict(
                    ds=ds,
                    k=k,
                    p=p,
                    seed=seed,
                    alpha=alpha,
                    attempted=int(attempted.sum()),
                    observed=int(n.sum()),
                )
                for method, box in guards.items():
                    w, v = mix(box, alpha)
                    c = (rem * w[None]).sum(2)
                    cases.append(
                        dict(**header, method=method, **outcome(c, nr, v, alpha, correct_floor=False))
                    )
                for method, choice in [
                    ("pooled", choose_box(a, n, p, alpha, shared=True)),
                    ("top2", choose_box(a, n, p, alpha)),
                    ("odds-shared", choose_direct(a, n, p, np.ones((1, k)), alpha)),
                    ("odds-menu", choose_direct(a, n, p, profiles, alpha)),
                ]:
                    t, x, v = choice
                    c = rem[:, :, t] * x[None]
                    cases.append(
                        dict(
                            **header, method=method, cut=t, retention=x.tolist(), **outcome(c, nr, v, alpha)
                        )
                    )
        rows.extend(cases)
        for alpha in risks:
            for method in ("cell", "cp", "pooled", "top2", "odds-shared", "odds-menu"):
                sub = [r for r in cases if r["method"] == method and r["alpha"] == alpha]
                x = dict(
                    ds=ds,
                    k=k,
                    p=p,
                    alpha=alpha,
                    method=method,
                    repeats=repeats,
                    positive=sum(r["lower"] > 1e-8 for r in sub),
                    fail=sum(r["fail"] for r in sub),
                    lower_fail=sum(r["lower_fail"] for r in sub),
                )
                for key in (
                    "lower",
                    "mincov",
                    "mincorrect",
                    "avg",
                    "null",
                    "risk",
                    "pixel_yield",
                    "acceptance",
                    "attempted",
                    "observed",
                ):
                    values = [r[key] for r in sub if r[key] is not None]
                    x[key] = float(np.mean(values)) if values else None
                    if key == "risk":
                        x["risk_defined"] = len(values)
                x["sd"] = float(np.std([r["mincov"] for r in sub], ddof=1))
                summary.append(x)
            print(
                ds,
                k,
                p,
                alpha,
                "positive/C",
                *[f"{r['positive']}/{r['mincov']:.3f}" for r in summary[-6:]],
                flush=True,
            )
    return rows, summary


def main(save=False):
    summary, rows = [], []
    for d in "MEH":
        for k in [3, 5, 7]:
            r, s = run(d, k)
            rows.extend(r)
            summary.extend(s)
    write_json("odds.json", summary)
    if save:
        write_json("odds_splits.json", rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--save-splits", action="store_true")
    main(parser.parse_args().save_splits)
