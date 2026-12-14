"""What would be achievable if all labels were visible?

Purely descriptive upper envelopes on the full pools, not deployable policies.
All comparisons refer to a common deterministic shared anchor. The mixed LP
keeps the depth point count in expectation. The cut search keeps it exactly.
"""

import numpy as np
from scipy.optimize import linprog

from frontier import GRID
from review_controls import cut3, write_json
from review_vision import scorer, load_pool, relative_good


def histograms(y, z, q, good_depth, grid):
    m = len(grid)
    t = np.searchsorted(grid, q, side="right") - 1

    def events(code, groups):
        h = np.bincount(code, minlength=groups * m).reshape(groups, m)
        return h[:, ::-1].cumsum(1)[:, ::-1].astype(float)

    table = events((3 * y + z) * m + t, 12).reshape(4, 3, m)
    utility = events((z * m + t)[good_depth], 3)
    n = np.bincount(y, minlength=4)
    return table, n, utility


def mixed(T, n, utility, min_hits, shared=False, alpha=0.1, beta=0.1, cover=False):
    m = T.shape[-1]
    g = 1 if shared else 3
    idx = np.arange(3)

    def flat(t):
        return t.sum(1) if shared else t.reshape(len(t), -1)

    right = np.zeros_like(T[:3])
    right[idx, idx] = T[idx, idx]
    cov = flat(T[:3] if cover else right) / n[:3, None]
    risk = flat((1.0 - alpha) * T[:3] - right) / n[:3, None]
    loss = -flat(utility[None]) / n.sum()
    A = np.c_[np.vstack([-cov, risk, flat(T[3:]) / n[3], loss]), np.r_[np.ones(3), np.zeros(5)]]
    eq = np.c_[np.kron(np.eye(g), np.ones((1, m))), np.zeros(g)]
    res = linprog(
        np.r_[np.zeros(g * m), -1.0],
        A_ub=A,
        b_ub=np.r_[np.zeros(6), beta, -min_hits / n.sum()],
        A_eq=eq,
        b_eq=np.ones(g),
        bounds=(0, 1),
        method="highs",
        options={"primal_feasibility_tolerance": 1e-9},
    )
    if not res.success:
        raise ValueError(res.message)
    return float(-res.fun)


def oracle(T, n, utility, alpha=0.1, beta=0.1):
    idx = np.arange(3)
    right = T[idx, idx]
    recall = right / n[:3, None]
    total = T.sum(1)
    ok = ((1.0 - alpha) * total[:3] <= right + 1e-9).all(0) & (total[3] <= beta * n[3] + 1e-9)
    s = int(np.flatnonzero(ok)[0])
    W = float(recall[:, s].min())
    baseline = float(utility[:, s].sum())
    record = dict(
        anchor_index=s,
        anchor_recall=W,
        anchor_yield=baseline / n.sum(),
        anchor_coverage=float((total[:3, s] / n[:3]).min()),
    )
    for tag, slack in (("equal", 0.0), ("one_pp", 0.01), ("two_pp", 0.02), ("unconstrained", 1.0)):
        required = max(0.0, baseline - slack * n.sum())
        gain = utility - utility[:, s, None]
        gain[0] += baseline - required
        _, det = cut3((T, T, n, n), alpha, beta, gain=gain, preserve=True, floors=recall)
        sh = mixed(T, n, utility, required, True, alpha, beta)
        sep = mixed(T, n, utility, required, False, alpha, beta)
        sh_cov = mixed(T, n, utility, required, True, alpha, beta, cover=True)
        sep_cov = mixed(T, n, utility, required, False, alpha, beta, cover=True)
        if min(det, sh) < W - 1e-7 or sep < max(det, sh) - 1e-7 or sep_cov < sh_cov - 1e-7:
            raise AssertionError("Oracle nesting failure")
        record[tag] = dict(
            deterministic=det, shared=sh, separate=sep, coverage_shared=sh_cov, coverage_separate=sep_cov
        )
    return record


def main():
    result = []
    for ds in "MEH":
        pool = load_pool(ds)
        active = pool["eligible"]
        for method in ("SG", "S2-nearest"):
            z, q = scorer(pool, method)
            d = pool["p"][np.arange(len(z)), z]
            good = relative_good(d, pool["truth"], pool["offset"])
            for grid_name, grid in [
                ("original", GRID),
                ("augmented", np.unique(np.r_[GRID, np.quantile(q, np.linspace(0, 1, 401))])),
            ]:
                T, n, u = histograms(pool["label"][active], z[active], q[active], good[active], grid)
                row = oracle(T, n, u)
                result.append(dict(ds=ds, method=method, grid=grid_name, m=len(grid), **row))
                print(
                    ds,
                    method,
                    grid_name,
                    *[
                        round(100 * x, 2)
                        for x in (
                            row["anchor_recall"],
                            row["anchor_yield"],
                            row["equal"]["deterministic"],
                            row["equal"]["shared"],
                            row["equal"]["separate"],
                            row["one_pp"]["separate"],
                            row["unconstrained"]["separate"],
                        )
                    ],
                    flush=True,
                )
    write_json("oracle_tradeoff.json", result)


if __name__ == "__main__":
    main()
