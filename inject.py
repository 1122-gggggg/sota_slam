"""Outlier injection: random vs. structured lattice-shift perceptual-aliasing cliques."""
from __future__ import annotations

from typing import List, Tuple
import numpy as np

from graph import Edge, PoseGraph, make_info_matrix, se2_between, se2_compose


def compute_num_outliers(n_inliers: int, outlier_ratio: float) -> int:
    """
    Given n_inliers and target outlier_ratio = n_out / (n_in + n_out),
    return n_out.
    """
    if outlier_ratio <= 0.0:
        return 0
    if outlier_ratio >= 0.95:
        outlier_ratio = 0.95
    return int(round(n_inliers * outlier_ratio / (1.0 - outlier_ratio)))


def inject_random_outliers(
    graph: PoseGraph,
    outlier_ratio: float,
    loop_sigma_xy: float = 0.04,
    loop_sigma_th: float = 0.015,
    seed: int = 100,
) -> PoseGraph:
    """
    Standard RPGO benchmark protocol (e.g., Carlone / GNC / TACO):
    add spurious loop edges between random non-adjacent node pairs (i, j) with random relative poses.
    """
    g = graph.copy()
    n_inliers = sum(1 for e in g.loop_edges if not e.is_outlier)
    n_out = compute_num_outliers(n_inliers, outlier_ratio)
    if n_out == 0:
        return g

    rng = np.random.default_rng(seed)
    info = make_info_matrix(loop_sigma_xy, loop_sigma_th, degeneracy_anisotropy=1.0)
    existing = {(e.i, e.j) for e in g.loop_edges}

    added = 0
    attempts = 0
    while added < n_out and attempts < n_out * 50:
        attempts += 1
        i = int(rng.integers(0, g.n_nodes - 15))
        j = int(rng.integers(i + 12, g.n_nodes))
        if (i, j) in existing:
            continue
        existing.add((i, j))
        # Random relative transform on the warehouse scale
        dx = float(rng.uniform(-10.0, 10.0))
        dy = float(rng.uniform(-10.0, 10.0))
        dth = float(rng.uniform(-np.pi, np.pi))
        z_rand = np.array([dx, dy, dth], dtype=np.float64)
        g.loop_edges.append(
            Edge(
                i=i,
                j=j,
                z=z_rand,
                info=info.copy(),
                kind="loop",
                is_outlier=True,
                cluster_id=-1,
            )
        )
        added += 1

    return g


def inject_lattice_outliers(
    graph: PoseGraph,
    outlier_ratio: float,
    lattice_shift_xy: Tuple[float, float] | None = None,
    loop_sigma_xy: float = 0.04,
    loop_sigma_th: float = 0.015,
    seed: int = 200,
    min_gap: int = 12,
) -> PoseGraph:
    """
    Structured perceptual-aliasing outlier injection:
    In a repetitive corridor/warehouse with period `Delta` (e.g. along-corridor bay spacing or adjacent aisle),
    false place recognition matches current trajectory segment J to a lattice-shifted location:
        x_j^{alt} = x_j + Delta_world (for j in revisit pass).
    All false loop closures generated under this shift are *mutually consistent* with one another AND
    with intra-pass odometry inside each segment, forming a consistent clique that lies along the
    low-observability corridor/planar direction.
    """
    g = graph.copy()
    n_inliers = sum(1 for e in g.loop_edges if not e.is_outlier)
    n_out = compute_num_outliers(n_inliers, outlier_ratio)
    if n_out == 0:
        return g

    rng = np.random.default_rng(seed)
    info = make_info_matrix(loop_sigma_xy, loop_sigma_th, degeneracy_anisotropy=1.0)

    # Default shift: 1 bay along corridor (+4.0m in x, the degenerate corridor axis) + 1 aisle in y
    if lattice_shift_xy is None:
        shift_w = np.array([4.0, g.aisle_spacing, 0.0], dtype=np.float64)
    else:
        shift_w = np.array([lattice_shift_xy[0], lattice_shift_xy[1], 0.0], dtype=np.float64)

    # Construct alternative shifted trajectory for the revisit pass
    split_idx = g.revisit_start
    if split_idx is None:
        raise ValueError("Set revisit_start before injecting a lattice shift")
    alt_poses = g.gt_poses.copy()
    alt_poses[split_idx:, :2] = alt_poses[split_idx:, :2] + shift_w[:2]

    # Candidate pairs between Pass 1 (0..split_idx) and Pass 2 (split_idx..N)
    # where under the lattice shift, node i and shifted node j appear co-located (perceptual aliasing!)
    candidates: List[Tuple[float, int, int]] = []
    existing = {(e.i, e.j) for e in g.loop_edges}
    for i in range(0, split_idx):
        for j in range(split_idx, g.n_nodes):
            if j - i < min_gap or (i, j) in existing:
                continue
            aliased_dist = float(np.linalg.norm(alt_poses[i, :2] - alt_poses[j, :2]))
            candidates.append((aliased_dist, i, j))

    # Sort by how closely the lattice shift aligns the two places (strongest perceptual aliasing first)
    candidates.sort(key=lambda t: t[0])
    if n_out > len(candidates):
        raise ValueError("Insufficient distinct cross-pass pairs")
    chosen = candidates[:n_out]

    for _, i, j in chosen:
        # Under the lattice-shifted hypothesis, the relative transform measured by the aliased sensor is:
        z_struct = se2_between(alt_poses[i], alt_poses[j])
        noise = np.array(
            [
                rng.normal(0.0, loop_sigma_xy),
                rng.normal(0.0, loop_sigma_xy),
                rng.normal(0.0, loop_sigma_th),
            ],
            dtype=np.float64,
        )
        z_noisy = se2_compose(z_struct, noise)
        g.loop_edges.append(
            Edge(
                i=i,
                j=j,
                z=z_noisy,
                info=info.copy(),
                kind="loop",
                is_outlier=True,
                cluster_id=1,
            )
        )

    return g
