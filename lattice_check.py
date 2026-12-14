"""CPU experiments for simultaneous integer recovery without group labels."""
import os
for name in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS"):
    os.environ[name] = "1"

from pathlib import Path
from time import perf_counter
import json
import numpy as np
from lattice import prepare
from conditional import conditional_rule, risk_floor_bounds
from paired_check import matched_pair
from solvers import solve_wls
from metrics import compute_ate_rmse


def observations(poses, odometry, loops):
    """World-x loop innovations and first-order covariance for an odometry chain.

    The origin and heading of pose zero fix the gauge. Each relative transform
    has independent right-composed noise. Input edges are plain (i,j,z,info).
    """
    m, n = len(loops), len(poses)
    if len(odometry) != n-1 or not all(i == k and j == k+1
            for k, (i, j, _, _) in enumerate(odometry)):
        raise ValueError("Expected ordered consecutive odometry edges")
    i, j = np.array([(a, b) for a, b, _, _ in loops]).T
    if np.any(i >= j):
        raise ValueError("Expected forward loops")
    z = np.stack([edge[2] for edge in loops])
    th = poses[i, 2]
    y = np.cos(th)*z[:, 0] - np.sin(th)*z[:, 1] + poses[i, 0] - poses[j, 0]
    end = np.arange(1, n)
    active = (end > i[:, None]) & (end <= j[:, None])
    J = np.zeros((m, n-1, 3))
    J[:, :, 0] = -np.cos(poses[end, 2])
    J[:, :, 1] = np.sin(poses[end, 2])
    J[:, :, 2] = poses[j, 1, None] - poses[end, 1]
    J *= active[:, :, None]
    noise = np.linalg.inv(np.stack([e[3] for e in [*odometry, *loops]]))
    L = np.linalg.cholesky(noise[:n-1])
    H = np.einsum("mki,kij->mkj", J, L).reshape(m, -1)
    angle = th + z[:, 2]
    U = np.column_stack((np.cos(angle), -np.sin(angle), np.zeros(m)))
    variance = np.einsum("mi,mij,mj->m", U, noise[n-1:], U)
    return y, H @ H.T + np.diag(variance)


def score(proposals, mask, truth):
    wrong = np.any(proposals != truth, axis=1) & mask
    return dict(n=len(mask), decisions=int(mask.sum()), errors=int(wrong.sum()),
                coverage=float(mask.mean()), risk=float(wrong.mean()),
                conditional=float(wrong.sum()/mask.sum()) if mask.any() else None)


def linear(n=30000):
    rng = np.random.default_rng(7219)
    rows = []
    m = 12
    for sigma in (.15, .65, .85):
        for tau in (.5, 1., 1.2, 1.5, 2., 4.):
            # Shared bridge noise plus independent sensing noise. No inlier count prior.
            C = tau**2 * np.ones((m, m)) + sigma**2 * np.eye(m)
            k = rng.integers(-2, 3, (n, m))
            y = 4*k + rng.normal(0, tau, (n, 1)) + rng.normal(0, sigma, (n, m))
            rule = prepare(C)
            p, mask = rule.decide(y)
            actual = score(p, mask, k)
            baseline = score(np.rint(y/4), np.ones(n, dtype=bool), k)
            wrong_model = prepare(np.diag(np.diag(C)))
            diagonal = score(*wrong_model.decide(y), k)
            strict = conditional_rule(C)
            direct = conditional_rule(C, tree=False)
            chosen = score(*strict.decide(y), k)
            rows.append(dict(sigma=sigma, tau=tau, tree=actual, independent_round=baseline,
                             diagonal=diagonal, oracle=rule.oracle_coverage,
                             floor=rule.coverage_floor, rho=rule.tree_risk,
                             strict=chosen, direct=score(*direct.decide(y), k),
                             strict_oracle=strict.oracle_coverage, strict_floor=strict.coverage_floor,
                             risk_floor=risk_floor_bounds(C), strict_bound=strict.risk_bound))
            print(f"sd={sigma} bridge={tau}  strict bounds=[{strict.coverage_floor:.3%},"
                  f"{strict.oracle_coverage:.3%}]  commit={chosen['coverage']:.3%}"
                  f"  conditional={chosen['conditional']}  direct={rows[-1]['direct']['coverage']:.2%}")
    return rows


def pack(edges):
    return [(e.i, e.j, e.z, e.info) for e in edges]


def warehouse(n=100):
    rows = []
    for a in (1, 5, 10):
        for mode in ("shared", "mixed"):
            trials = []
            for t in range(n):
                seed = 30000 + 37*t
                g = matched_pair(seed, a)[int(mode == "mixed")]
                np.random.default_rng(seed+10).shuffle(g.loop_edges)
                y, C = observations(g.odom_poses, pack(g.odom_edges), pack(g.loop_edges))
                rule = conditional_rule(C)
                k, yes = rule.decide(y)
                d, take = conditional_rule(C, tree=False).decide(y)
                u, loose = prepare(C).decide(y)
                # Evaluation labels are accessed only after the decision.
                truth = np.array([{0:0, 1:1, 2:-1}[e.cluster_id] for e in g.loop_edges])
                result = dict(seed=seed, commit=bool(yes[0]),
                              direct=bool(take[0]), direct_error=bool(take[0] and np.any(d[0] != truth)),
                              loose=bool(loose[0]), loose_error=bool(loose[0] and np.any(u[0] != truth)),
                              error=bool(yes[0] and np.any(k[0] != truth)),
                              rounding_error=bool(np.any(np.rint(y / 4) != truth)))
                if yes[0]:
                    x, _ = solve_wls(g, loop_weights=(k[0] == 0).astype(float))
                    result["ate"] = compute_ate_rmse(g.gt_poses, x)
                trials.append(result)
            committed = sum(r["commit"] for r in trials)
            wrong = sum(r["error"] for r in trials)
            baseline = sum(r["rounding_error"] for r in trials)
            good = sum(r.get("ate", np.inf) <= .5 for r in trials)
            comparisons = {key: sum(r[key] for r in trials) for key in
                           ("direct", "direct_error", "loose", "loose_error")}
            print(comparisons)
            print(f"a={a} {mode:6s}  commit={committed}/{n}  errors={wrong}"
                  f"  rounding errors={baseline}  commit+ATE pass={good}")
            rows.append(dict(a=a, mode=mode, n=n, decisions=committed, errors=wrong,
                             conditional=wrong/committed if committed else None,
                             rounding_errors=baseline, ate_pass_and_commit=good, trials=trials, **comparisons))
    return rows


if __name__ == "__main__":
    t = perf_counter()
    report = dict(period=4., alpha=.01, linear_seed=7219, linear=linear(), warehouse=warehouse())
    path = Path(__file__).with_name("results") / "lattice.json"
    path.parent.mkdir(exist_ok=True)
    path.write_text(json.dumps(report, indent=2, allow_nan=False), encoding="utf-8")
    print(f"{perf_counter()-t:.2f} s excluding imports")
