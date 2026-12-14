"""Linearized separation and a two-pass Gaussian sanity check. CPU only."""
import os
for key in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS"):
    os.environ[key] = "1"

import json
from math import erfc, sqrt
from pathlib import Path
from time import perf_counter
import numpy as np
from graph import se2_between, se2_error_and_jacobians
from paired_check import matched_pair


def separation(A, offset):
    """Distance between parallel mean spaces in whitened observation coordinates."""
    x = np.linalg.lstsq(A, offset, rcond=None)[0]
    return float(np.linalg.norm(offset - A @ x))


def error_rate(distance):
    return 0.5 * erfc(distance / sqrt(8.))


def two_pass(m, tau, sigma, delta, rng, n=20000):
    # Unknown relative translation. One odometry bridge, m conditionally independent loops.
    A = np.r_[1 / tau, np.full(m, 1 / sigma)][:, None]
    offset = np.r_[0., np.full(m, delta / sigma)]
    d = separation(A, offset)
    closed = abs(delta) / sqrt(tau**2 + sigma**2 / m)
    np.testing.assert_allclose(d, closed, rtol=1e-10)
    h = rng.integers(2, size=n)
    bridge = rng.normal(0, tau, n)
    loops = h * delta + rng.normal(0, sigma, (m, n))
    picks = delta * (loops.mean(axis=0) - bridge) > delta**2 / 2
    return dict(m=m, tau=tau, sigma=sigma, delta=delta, n=n, distance=d,
                predicted=error_rate(d), observed=float(np.mean(picks != h)))


def warehouse_distance(g, trusted):
    """Oracle diagnostic at nominal geometry. Keep candidate identities fixed."""
    A, offset = [], []
    for edge in g.odom_edges + g.loop_edges:
        if edge.kind == "loop" and not edge.is_outlier and not trusted:
            continue
        i, j = edge.i, edge.j
        a, b = g.gt_poses[[i, j]]
        z = se2_between(a, b)
        _, Ji, Jj = se2_error_and_jacobians(a, b, z)
        J = np.zeros((3, 3 * g.n_nodes))
        J[:, 3*i:3*i+3] = Ji
        J[:, 3*j:3*j+3] = Jj
        W = np.linalg.cholesky(edge.info).T
        A.append(W @ J[:, 3:])  # anchor node zero exactly
        shift = np.zeros(3)
        if edge.is_outlier:
            shift[0] = 4. if edge.cluster_id == 1 else -4.
        offset.append(W @ Jj @ shift)
    return separation(np.vstack(A), np.concatenate(offset))


def main():
    t = perf_counter()
    rng = np.random.default_rng(2026)
    rows = [two_pass(m, tau, .04, 4., rng)
            for tau in (.5, 2., 4., 8.) for m in (1, 16)]
    print("tau(m)  loops  predicted error  observed error")
    for r in rows:
        print(f"{r['tau']:6.1f}  {r['m']:5d}  {r['predicted']:15.3%}  {r['observed']:14.3%}")
    distances = []
    for a in (1, 5):
        for name, g in zip(("shared", "mixed"), matched_pair(1000, a)):
            for trusted in (False, True):
                d = warehouse_distance(g, trusted)
                distances.append(dict(anisotropy=a, shift=name, trusted=trusted, distance=d))
                print(f"a={a} {name:6s} trusted={str(trusted):5s} D={d:.3f}")
    out = Path(__file__).with_name("results")
    out.mkdir(exist_ok=True)
    (out / "theory.json").write_text(json.dumps(
        dict(seed=2026, two_pass=rows, geometry_seed=1000, warehouse=distances),
        indent=2), encoding="utf-8")
    print(f"{perf_counter()-t:.3f} s excluding imports")


if __name__ == "__main__":
    main()
