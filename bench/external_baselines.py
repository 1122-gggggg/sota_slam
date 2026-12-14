"""Head-to-head benchmark against external calibration, confidence-sequence, and abstention baselines."""
import os
for _key in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[_key] = "1"
import json
import time
from math import log
from pathlib import Path

import numpy as np
from scipy.optimize import linprog
from scipy.special import betainc, gammaln

from frontier import DELTA, GRID, arrays, counts, intervals, opt, out, scores

FRACTIONS = (0.10, 0.15, 0.20, 0.35, 0.50)
TARGETS = {"M": 0.25, "E": 0.495}
METHODS = (
    "LTT-FST",
    "LTT-Holm",
    "CP-Holm-3D-21",
    "CP-Holm-3D-201",
    "WSR-PPR",
    "Kalan-CC",
    "Ours-Matched",
    "Ours-Slotwise",
)


def eval_metrics(T, N, alpha=0.1, beta=0.1, lower=0.0):
    """Evaluate coverage, disparity, selective risk, miss rate, and budget violations."""
    c = T.sum(axis=1)
    cov = c[:3] / N[:3]
    mincov = float(np.min(cov))
    avg = float(c[:3].sum() / N[:3].sum())
    slot_gap = float(np.max(cov) - np.min(cov))
    e3 = np.where(c[:3] > 1e-10, 1.0 - np.diag(T[:3]) / np.maximum(c[:3], 1e-15), 0.0)
    risk = float(np.max(e3))
    risk_gap = float(np.max(e3) - np.min(e3))
    null = float(c[3] / N[3])
    totalerr = float(1.0 - np.trace(T[:3]) / c.sum()) if c.sum() > 1e-10 else 0.0
    violated = bool(
        np.any((1.0 - alpha) * c[:3] - np.diag(T[:3]) > 1e-7 * N[:3])
        or (c[3] > beta * N[3] + 1e-7 * N[3])
    )
    lower_failure = bool(mincov + 1e-7 < lower)
    return dict(
        lower=float(lower),
        mincov=mincov,
        avg=avg,
        slot_gap=slot_gap,
        risk=risk,
        risk_gap=risk_gap,
        null=null,
        totalerr=totalerr,
        violated=violated,
        lower_failure=lower_failure,
    )


def cp_lower_vec(a_arr, p, eta_arr):
    """Exact Clopper-Pearson lower bound on remainder count R = M - A for A ~ Bin(M, p)."""
    a = np.asarray(a_arr, dtype=np.float64)
    eta = np.broadcast_to(np.asarray(eta_arr, dtype=np.float64), a.shape)
    pos = a >= 1.0
    if not np.any(pos):
        return np.zeros_like(a)
    av, ev = a[pos], eta[pos]
    lo = np.zeros_like(av, dtype=np.int64)
    hi = np.maximum(16, (av * (1.0 - p) / p * 2.0 + 60.0).astype(np.int64))
    while True:
        mask = betainc(av, hi, p) <= ev
        if not np.any(mask):
            break
        hi[mask] *= 2
    for _ in range(34):
        if np.all(lo >= hi):
            break
        mid = (lo + hi + 1) // 2
        prob = np.where(mid >= 1, betainc(av, np.maximum(mid, 1), p), 0.0)
        ok = prob <= ev
        lo = np.where(ok, mid, lo)
        hi = np.where(ok, hi, mid - 1)
    out_arr = np.zeros_like(a)
    out_arr[pos] = lo.astype(np.float64)
    return out_arr


def cp_upper_vec(a_arr, p, eta_arr):
    """Exact Clopper-Pearson upper bound on remainder count R = M - A for A ~ Bin(M, p)."""
    a = np.asarray(a_arr, dtype=np.float64)
    eta = np.broadcast_to(np.asarray(eta_arr, dtype=np.float64), a.shape)
    lo = np.zeros_like(a, dtype=np.int64)
    hi = np.maximum(32, ((a + 10.0) * (1.0 - p) / p * 2.0 + 100.0).astype(np.int64))
    while True:
        mask = betainc(hi + 1.0, a + 1.0, 1.0 - p) > eta
        if not np.any(mask):
            break
        hi[mask] *= 2
    for _ in range(34):
        if np.all(lo >= hi):
            break
        mid = (lo + hi) // 2
        ok = betainc(mid + 1.0, a + 1.0, 1.0 - p) <= eta
        hi = np.where(ok, mid, hi)
        lo = np.where(ok, lo, mid + 1)
    return lo.astype(np.float64)


def log_hypergeom_pmf(a, N, M, t):
    """Log PMF of Hypergeom(N, M, t) at count a."""
    valid = (M >= a) & ((N - M) >= (t - a)) & (M >= 0) & (M <= N)
    M_s = np.where(valid, M, a)
    lp = (
        gammaln(M_s + 1.0) - gammaln(a + 1.0) - gammaln(M_s - a + 1.0)
        + gammaln(N - M_s + 1.0) - gammaln(t - a + 1.0) - gammaln(N - M_s - (t - a) + 1.0)
        - (gammaln(N + 1.0) - gammaln(t + 1.0) - gammaln(N - t + 1.0))
    )
    return np.where(valid, lp, -np.inf)


def wsr_bounds_vec(a_arr, N_pool, t_aud, eta):
    """Waudby-Smith & Ramdas (2020) Beta(1,1)-Binomial PPR confidence sequence without replacement."""
    log_th = log(eta) - log(t_aud + 1.0)
    a = np.asarray(a_arr, dtype=np.float64)
    N_rem = int(N_pool - t_aud)
    r_mode = np.clip(np.round(a * N_rem / max(1, t_aud)), 0, N_rem).astype(np.int64)
    best_lp = log_hypergeom_pmf(a, N_pool, a + r_mode, t_aud)
    for delta_r in (-2, -1, 1, 2):
        cand = np.clip(r_mode + delta_r, 0, N_rem)
        lp_c = log_hypergeom_pmf(a, N_pool, a + cand, t_aud)
        better = lp_c > best_lp
        r_mode = np.where(better, cand, r_mode)
        best_lp = np.where(better, lp_c, best_lp)

    lo = np.zeros_like(r_mode)
    hi = r_mode.copy()
    for _ in range(22):
        mid = (lo + hi) // 2
        inside = log_hypergeom_pmf(a, N_pool, a + mid, t_aud) > log_th
        hi = np.where(inside, mid, hi)
        lo = np.where(inside, lo, mid + 1)
    lo_out = np.where((a == 0) | (log_hypergeom_pmf(a, N_pool, a, t_aud) > log_th), 0, lo).astype(np.float64)

    lo = r_mode.copy()
    hi = np.full_like(r_mode, N_rem)
    for _ in range(22):
        mid = (lo + hi + 1) // 2
        inside = log_hypergeom_pmf(a, N_pool, a + mid, t_aud) > log_th
        lo = np.where(inside, mid, lo)
        hi = np.where(inside, hi, mid - 1)
    hi_out = np.where(log_hypergeom_pmf(a, N_pool, a + N_rem, t_aud) > log_th, N_rem, lo).astype(np.float64)
    return lo_out, hi_out


def solve_ltt_fst(a, n, p, delta=DELTA, alpha=0.1, beta=0.1):
    """Learn-then-Test fixed-sequence testing from highest confidence threshold downward."""
    eta = delta / 22.0
    lo = cp_lower_vec(a[:, :, :-1], p, eta)
    hi = cp_upper_vec(a[:, :, :-1], p, eta)
    nl = cp_lower_vec(n, p, eta)
    nh = cp_upper_vec(n, p, eta)
    diag = lo[np.arange(3), np.arange(3)]
    wrong = hi[:3].sum(axis=1) - hi[np.arange(3), np.arange(3)]
    feas = ((1.0 - alpha) * wrong <= alpha * diag).all(axis=0) & (hi[3].sum(axis=0) <= beta * nl[3])
    best_k, best_v = 201, 0.0
    for k_idx in range(200, -1, -1):
        if feas[k_idx]:
            v_k = float((lo[:3, :, k_idx].sum(axis=1) / nh[:3]).min())
            if v_k > best_v:
                best_v, best_k = v_k, k_idx
        else:
            break
    w = np.zeros((3, 202))
    w[:, best_k] = 1.0
    return w, best_v


def solve_ltt_holm(a, n, p, delta=DELTA, alpha=0.1, beta=0.1):
    """Learn-then-Test exact binomial Clopper-Pearson + Holm step-down over shared thresholds."""
    A_diag = a[np.arange(3), np.arange(3), :-1]
    A_wrong = a[:3, :, :-1].sum(axis=1) - A_diag
    A_miss_acc = a[3, :, :-1].sum(axis=0)
    nl3 = float(cp_lower_vec(n[3:4], p, 0.05 * delta)[0])
    nh = cp_upper_vec(n[:3], p, 0.05 * delta)
    lo_e = np.full(201, 1e-12)
    hi_e = np.full(201, 0.65 * delta)
    for _ in range(26):
        mid_e = 0.5 * (lo_e + hi_e)
        ec = mid_e / 7.0
        d_lo = cp_lower_vec(A_diag, p, ec[None, :])
        w_hi = cp_upper_vec(A_wrong, p, ec[None, :])
        m_hi = cp_upper_vec(A_miss_acc, p, ec)
        ok = (((1.0 - alpha) * w_hi <= alpha * d_lo).all(axis=0)) & (m_hi <= beta * nl3)
        hi_e = np.where(ok, mid_e, hi_e)
        lo_e = np.where(ok, lo_e, mid_e)
    ec_top = np.full(201, (0.65 * delta) / 7.0)
    ok_top = (
        ((1.0 - alpha) * cp_upper_vec(A_wrong, p, ec_top[None, :]) <= alpha * cp_lower_vec(A_diag, p, ec_top[None, :])).all(axis=0)
        & (cp_upper_vec(A_miss_acc, p, ec_top) <= beta * nl3)
    )
    pvals = np.where(ok_top, hi_e, 1.0)
    order = np.argsort(pvals)
    rejected = np.zeros(201, dtype=bool)
    for rank, k_idx in enumerate(order):
        if pvals[k_idx] <= (0.65 * delta) / (201 - rank):
            rejected[k_idx] = True
        else:
            break
    lo_acc = cp_lower_vec(a[:3, :, :-1].sum(axis=1), p, (0.15 * delta) / (3.0 * 201.0))
    if rejected.any():
        floors = (lo_acc / nh[:, None]).min(axis=0)
        best_k = int(np.argmax(np.where(rejected, floors, -1.0)))
        best_v = float(floors[best_k])
    else:
        best_k, best_v = 201, 0.0
    w = np.zeros((3, 202))
    w[:, best_k] = 1.0
    return w, max(0.0, best_v)


def solve_cp_holm_3d(a_sub, n, p, delta=DELTA, alpha=0.1, beta=0.1):
    """Exact Clopper-Pearson + Holm step-down across all m^3 deterministic slot-wise threshold triples."""
    m = a_sub.shape[2] - 1
    M_H = m ** 3
    delta_H = 0.70 * delta
    nl3 = float(cp_lower_vec(n[3:4], p, 0.04 * delta)[0])
    nh = cp_upper_vec(n[:3], p, 0.04 * delta)
    lo_cov = cp_lower_vec(a_sub[:3, :, :-1], p, (0.14 * delta) / (9.0 * m))

    def count_and_best(eta_hyp, want_best=False):
        ec = eta_hyp / 12.0
        d_lo = cp_lower_vec(a_sub[np.arange(3), np.arange(3), :-1], p, ec)
        hi_all = cp_upper_vec(a_sub[:, :, :-1], p, ec)
        rho = alpha / (1.0 - alpha)
        rhs0, rhs1, rhs2 = rho * d_lo[0], rho * d_lo[1], rho * d_lo[2]
        rhs_m = beta * nl3
        total_rej = 0
        best_v = -1.0
        best_triple = None
        g0_23 = hi_all[0, 1, :, None] + hi_all[0, 2, None, :]
        m_23 = hi_all[3, 1, :, None] + hi_all[3, 2, None, :]
        if want_best:
            c0_23 = (lo_cov[0, 1, :, None] + lo_cov[0, 2, None, :]) / nh[0]
            c1_23 = (lo_cov[1, 1, :, None] + lo_cov[1, 2, None, :]) / nh[1]
            c2_23 = (lo_cov[2, 1, :, None] + lo_cov[2, 2, None, :]) / nh[2]
        for t1 in range(m):
            ok = g0_23 <= rhs0[t1] + 1e-12
            ok &= (hi_all[1, 0, t1] + hi_all[1, 2, None, :]) <= rhs1[:, None] + 1e-12
            ok &= (hi_all[2, 0, t1] + hi_all[2, 1, :, None]) <= rhs2[None, :] + 1e-12
            ok &= (hi_all[3, 0, t1] + m_23) <= rhs_m + 1e-12
            cnt = int(np.count_nonzero(ok))
            total_rej += cnt
            if want_best and cnt > 0:
                v23 = np.minimum(
                    np.minimum(lo_cov[0, 0, t1] / nh[0] + c0_23, lo_cov[1, 0, t1] / nh[1] + c1_23),
                    lo_cov[2, 0, t1] / nh[2] + c2_23,
                )
                v_masked = np.where(ok, v23, -1.0)
                idx_flat = int(np.argmax(v_masked))
                val = float(v_masked.ravel()[idx_flat])
                if val > best_v:
                    best_v = val
                    best_triple = (t1, idx_flat // m, idx_flat % m)
        return total_rej, best_v, best_triple

    k = 0
    while k < M_H:
        eta = delta_H / (M_H - k)
        k_new, _, _ = count_and_best(eta, want_best=False)
        if k_new <= k:
            break
        k = k_new
    w = np.zeros((3, m + 1))
    if k == 0:
        w[:, m] = 1.0
        return w, 0.0
    _, best_v, triple = count_and_best(delta_H / (M_H - k + 1), want_best=True)
    if triple is None or best_v <= 0.0:
        w[:, m] = 1.0
        return w, 0.0
    for j_slot, tj in enumerate(triple):
        w[j_slot, tj] = 1.0
    return w, max(0.0, best_v)


def solve_wsr_ppr(a, n, N_pool, t_aud, delta=DELTA, alpha=0.1, beta=0.1):
    """Waudby-Smith & Ramdas (2020) without-replacement Beta(1,1)-Binomial PPR LP."""
    eta = delta / (12.0 * 201.0 + 4.0)
    lo = np.zeros_like(a, dtype=float)
    hi = np.zeros_like(a, dtype=float)
    lo[:, :, :-1], hi[:, :, :-1] = wsr_bounds_vec(a[:, :, :-1], N_pool, t_aud, eta)
    nl, nh = wsr_bounds_vec(n, N_pool, t_aud, eta)
    return opt((lo, hi, nl, nh), False, alpha, beta)


def solve_kalan_cc(box, alpha=0.1, beta=0.1):
    """Kalan, Deng & Hamidi (2026) class-conditional error abstention LP on prefix martingale box."""
    lo, hi, nl, nh = box
    m = len(GRID)
    cov_vec = lo[:3].reshape(3, 3 * m).sum(axis=0)
    A_rows, b_rows = [], []
    for i in range(3):
        row = hi[i].copy()
        row[i] = 0.0
        A_rows.append(row.reshape(-1))
        b_rows.append(alpha * nl[i])
    A_rows.append(hi[3].reshape(-1))
    b_rows.append(beta * nl[3])
    E = np.kron(np.eye(3), np.ones((1, m)))
    r = linprog(
        -cov_vec,
        A_ub=np.vstack(A_rows),
        b_ub=np.array(b_rows),
        A_eq=E,
        b_eq=np.ones(3),
        bounds=(0, 1),
        method="highs",
        options={"primal_feasibility_tolerance": 1e-9},
    )
    if not r.success:
        raise RuntimeError(r.message)
    w = r.x.reshape(3, m)
    cert_min = float(min((lo[:3] * w[None, :, :]).sum(axis=(1, 2)) / nh[:3]))
    return w, max(0.0, cert_min)


def run(repeats=20):
    scenes, _, Y, S, idx, _ = arrays()
    dataset = np.array([s["ds"] for s in scenes])[idx]
    cols21 = np.r_[np.arange(0, 201, 10), 201]
    rows = []
    pool_sizes = {}
    for ds in ("M", "E"):
        y = Y[dataset == ds]
        N_pool = len(y)
        pool_sizes[ds] = N_pool
        methods = scores(S[dataset == ds], np.load(root_cache(ds, "to")))
        strong = np.load(root_cache(ds, "strong"))[:, :3]
        deep = np.load(root_cache(ds, "deep"))[:, :3]
        scorers = {
            "Base": methods["Learned"],
            "HIT": (deep.argmax(axis=1), deep.max(axis=1)),
            "SG": (strong.argmax(axis=1), strong.max(axis=1)),
        }
        for s_name, (z, q) in scorers.items():
            total, N_tot = counts(y, z, q)
            fracs = FRACTIONS if s_name == "SG" else (0.50,)
            for p in fracs:
                for j in range(repeats):
                    rand = np.random.default_rng(41100 + j).random(N_pool)
                    cal = rand < p
                    t_aud = int(cal.sum())
                    a, n = counts(y[cal], z[cal], q[cal])
                    rem_t, rem_N = total - a, N_tot - n

                    box_pre = intervals(a, n, p, "prefix")
                    w_sh, _ = opt(box_pre, True, 0.1, 0.1)
                    hits_sh = (box_pre[0][:3] * w_sh[None, :, :]).sum()
                    w_sw, v_sw = opt(box_pre, False, 0.1, 0.1)
                    w_ma, v_ma = opt(box_pre, False, 0.1, 0.1, min_hits=hits_sh)
                    upper_sw = opt(box_pre, False, 0.1, 0.1, outer=True)[1]
                    oracle_sw = opt((rem_t, rem_t, rem_N, rem_N), False, 0.1, 0.1)[1]

                    w_fst, v_fst = solve_ltt_fst(a, n, p)
                    w_holm, v_holm = solve_ltt_holm(a, n, p)
                    w_21, v_21 = solve_cp_holm_3d(a[:, :, cols21], n, p)
                    w_201, v_201 = solve_cp_holm_3d(a, n, p)
                    w_wsr, v_wsr = solve_wsr_ppr(a, n, N_pool, t_aud)
                    w_ka, v_ka = solve_kalan_cc(box_pre)

                    configs = [
                        ("LTT-FST", w_fst, v_fst, rem_t),
                        ("LTT-Holm", w_holm, v_holm, rem_t),
                        ("CP-Holm-3D-21", w_21, v_21, rem_t[:, :, cols21]),
                        ("CP-Holm-3D-201", w_201, v_201, rem_t),
                        ("WSR-PPR", w_wsr, v_wsr, rem_t),
                        ("Kalan-CC", w_ka, v_ka, rem_t),
                        ("Ours-Matched", w_ma, v_ma, rem_t),
                        ("Ours-Slotwise", w_sw, v_sw, rem_t),
                    ]
                    for m_name, w, v, r_tab in configs:
                        T = (r_tab * w[None, :, :]).sum(axis=2)
                        met = eval_metrics(T, rem_N, 0.1, 0.1, v)
                        if m_name == "Ours-Slotwise":
                            met["upper"] = float(upper_sw)
                            met["oracle"] = float(oracle_sw)
                            met["outer_failure"] = bool(oracle_sw > upper_sw + 1e-7)
                        rows.append(dict(target=ds, scorer=s_name, audit=p, seed=j, method=m_name, **met))
                print(ds, s_name, f"p={p:.2f} done", flush=True)

    out.mkdir(exist_ok=True)
    (out / "external_baselines.json").write_text(json.dumps(rows, indent=1, allow_nan=False))

    keys = sorted({(r["target"], r["scorer"], r["audit"], r["method"]) for r in rows})
    mean_rows = []
    for key in keys:
        sub = [r for r in rows if (r["target"], r["scorer"], r["audit"], r["method"]) == key]
        row = dict(zip(("target", "scorer", "audit", "method"), key))
        for fld in ("lower", "mincov", "avg", "slot_gap", "risk", "risk_gap", "null", "totalerr", "upper", "oracle"):
            vals = [r[fld] for r in sub if r.get(fld) is not None]
            row[fld] = float(np.mean(vals)) if vals else None
        row["sd"] = float(np.std([r["mincov"] for r in sub], ddof=1))
        row["fail"] = int(sum(r["violated"] for r in sub))
        row["lower_fail"] = int(sum(r["lower_failure"] for r in sub))
        row["bound_fail"] = int(sum(r.get("outer_failure", False) or r["lower_failure"] for r in sub))
        mean_rows.append(row)

    label_eff = {}
    for ds, tau in TARGETS.items():
        label_eff[ds] = {}
        N_pool = pool_sizes[ds]
        for m_name in METHODS:
            req = None
            for p in FRACTIONS:
                r = next(
                    x for x in mean_rows
                    if x["target"] == ds and x["scorer"] == "SG" and x["audit"] == p and x["method"] == m_name
                )
                if r["fail"] == 0 and r["lower"] >= tau:
                    req = int(round(p * N_pool))
                    break
            label_eff[ds][m_name] = req

    summary = dict(targets=TARGETS, pool_sizes=pool_sizes, label_efficiency=label_eff, rows=mean_rows)
    (out / "external_mean.json").write_text(json.dumps(summary, indent=1, allow_nan=False))
    return summary


def root_cache(ds, prefix):
    from frontier import cache
    return cache / f"{prefix}{ds}.npy"


if __name__ == "__main__":
    t0 = time.time()
    summary = run()
    print("Label efficiency (req_labels):", summary["label_efficiency"])
    for r in summary["rows"]:
        if r["scorer"] == "SG" and r["audit"] in (0.10, 0.50):
            print(
                f"{r['target']} p={r['audit']:.2f} {r['method']:15s}",
                f"v-={100*r['lower']:5.2f} C={100*r['mincov']:5.2f} avg={100*r['avg']:5.2f}",
                f"dC={100*r['slot_gap']:5.2f} E={100*r['risk']:5.2f} dE={100*r['risk_gap']:5.2f}",
                f"F={100*r['null']:5.2f} Fail={r['fail']}/20",
            )
    print("Elapsed:", round(time.time() - t0, 2), "s")
