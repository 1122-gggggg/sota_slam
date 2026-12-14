"""Paired GNC experiment on equal endpoints, noise and shift magnitudes."""
import json
from pathlib import Path
import run_kill_test as bench  # configure BLAS before importing NumPy
import numpy as np
from graph import rot2d


def matched_pair(seed, anisotropy, min_gap=12):
    base = bench.generate_warehouse_graph(seed=seed, degeneracy_anisotropy=anisotropy)
    same = bench.inject_lattice_outliers(base, .40, (4., 0.), seed=seed + 2, min_gap=min_gap)
    mixed = same.copy()
    indices = np.arange(len(base.loop_edges), len(mixed.loop_edges))
    # Keep the same sensor noise. Flip five of eleven planted offsets.
    for k in np.random.default_rng(seed + 3).permutation(indices)[:len(indices) // 2]:
        e = mixed.loop_edges[k]
        e.z[:2] -= rot2d(-base.gt_poses[e.i, 2]) @ np.array([8., 0.])
        e.cluster_id = 2
    return same, mixed


def run_pairs(min_gap, n=12, start=1000, filename=None):
    rows = []
    for a in (1, 5):
        for t in range(n):
            seed = start + 37 * t
            row = dict(seed=seed, anisotropy=a)
            for name, g in zip(("shared", "mixed"), matched_pair(seed, a, min_gap)):
                r = bench.solve_gnc_gm(g)
                m = bench.evaluate_solution(g, r.poses, r.loop_weights)
                row[name] = dict(vars(m), accepted_false=[[e.i, e.j] for e, w in zip(g.loop_edges, r.loop_weights) if e.is_outlier and w >= .5])
            rows.append(row)
        for name in ("shared", "mixed"):
            metrics = [r[name] for r in rows if r["anisotropy"] == a]
            print(f"a={a} {name:6s}  success={sum(m['success'] for m in metrics)}/{n}"
                  f"  mean ATE={np.mean([m['ate_rmse'] for m in metrics]):.3f} m"
                  f"  FPR={np.mean([m['false_positive_rate'] for m in metrics]):.1%}")
    out = Path(__file__).with_name("results")
    out.mkdir(exist_ok=True)
    filename = filename or ("paired.json" if min_gap == 12 else "paired_no_gap.json")
    (out / filename).write_text(json.dumps(rows, indent=2), encoding="utf-8")


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--holdout", action="store_true")
    if parser.parse_args().holdout:
        run_pairs(12, 100, 10000, "holdout.json")
        raise SystemExit
    for gap in (0, 12):
        print(f"Minimum node gap {gap}")
        run_pairs(gap)
