"""Pose Graph Optimization baselines: L2 Gauss-Newton, GNC-GM, PCM (Max-Clique), and IPC/TACO-style online consensus."""
from __future__ import annotations

from dataclasses import dataclass
from typing import List, Optional, Set, Tuple
import numpy as np

from graph import Edge, PoseGraph, se2_between, se2_compose, se2_error_and_jacobians, se2_inverse, wrap_angle


@dataclass
class SolverResult:
    poses: np.ndarray  # (N, 3) estimated poses
    loop_weights: np.ndarray  # (M,) in [0, 1] weight / selection assigned to each loop edge
    iterations: int


def _apply_Pose_delta(poses: np.ndarray, dx: np.ndarray) -> np.ndarray:
    """Update poses[i] <- poses[i] + dx[3i:3i+3] with angle wrapping."""
    out = poses.copy()
    d = dx.reshape((-1, 3))
    out[:, :2] += d[:, :2]
    out[:, 2] = wrap_angle(out[:, 2] + d[:, 2])
    return out


def _linearize(poses, i, j, z):
    """Batch of SE(2) residuals and 3x6 Jacobians, ordered [i, j]."""
    a, b = poses[i], poses[j]
    alpha = a[:, 2] + z[:, 2]
    c, s = np.cos(alpha), np.sin(alpha)
    cz, sz = np.cos(z[:, 2]), np.sin(z[:, 2])
    dx, dy = (b[:, :2] - a[:, :2]).T
    x, y = c * dx + s * dy, -s * dx + c * dy
    err = np.column_stack((
        x - cz * z[:, 0] - sz * z[:, 1],
        y + sz * z[:, 0] - cz * z[:, 1],
        wrap_angle(b[:, 2] - alpha),
    ))
    J = np.zeros((len(i), 3, 6))
    J[:, 0, 0], J[:, 0, 1], J[:, 0, 2] = -c, -s, y
    J[:, 1, 0], J[:, 1, 1], J[:, 1, 2] = s, -c, -x
    J[:, 2, 2] = -1
    J[:, :, 3:] = -J[:, :, :3]
    J[:, :2, 5] = 0
    return err, J


def solve_wls(
    graph: PoseGraph,
    loop_weights: Optional[np.ndarray] = None,
    init_poses: Optional[np.ndarray] = None,
    max_iters: int = 25,
    tol: float = 1e-5,
    damping: float = 1e-4,
    active_loops: Optional[List[Edge]] = None,
    odom_scale: float = 1.0,
) -> Tuple[np.ndarray, int]:
    """
    Weighted nonlinear least squares on SE(2) via damped Gauss-Newton / Levenberg-Marquardt.
    Node 0 is anchored with strong prior.
    """
    poses = (graph.odom_poses if init_poses is None else init_poses).copy()
    loops = graph.loop_edges if active_loops is None else active_loops
    if loop_weights is None:
        w = np.ones(len(loops), dtype=np.float64)
    else:
        w = np.asarray(loop_weights, dtype=np.float64)

    n = graph.n_nodes
    dim = 3 * n

    if w.shape != (len(loops),):
        raise ValueError("One weight required per loop")
    edges = graph.odom_edges + list(loops)
    scales = np.r_[np.full(len(graph.odom_edges), odom_scale), np.where(w > 1e-9, w, 0.)]
    if not edges:
        return poses, 0
    i, j = np.array([(e.i, e.j) for e in edges]).T
    z = np.stack([e.z for e in edges])
    omega = np.stack([e.info for e in edges]) * scales[:, None, None]
    cols = (3 * np.stack((i, j), axis=1)[:, :, None] + np.arange(3)).reshape(-1, 6)
    indices = (cols[:, :, None] * dim + cols[:, None, :]).ravel()
    diagonal = np.diag_indices(dim)
    for it in range(1, max_iters + 1):
        err, J = _linearize(poses, i, j, z)
        jt_omega = J.transpose(0, 2, 1) @ omega
        # Scatter-add repeated endpoints, including edges shared across cliques.
        H = np.bincount(indices, (jt_omega @ J).ravel(), minlength=dim**2).reshape(dim, dim)
        b = np.bincount(cols.ravel(), (jt_omega @ err[:, :, None]).ravel(), minlength=dim)
        H[diagonal] += damping
        H[:3, :3] += np.eye(3) * 1e8
        try:
            dx = -np.linalg.solve(H, b)
        except np.linalg.LinAlgError:
            dx = -np.linalg.lstsq(H, b, rcond=None)[0]

        poses = _apply_Pose_delta(poses, dx)
        if float(np.linalg.norm(dx)) < tol:
            return poses, it

    return poses, max_iters


def compute_mahalanobis_sq(poses: np.ndarray, edges: List[Edge]) -> np.ndarray:
    """Compute r_k^2 = e_k^T Omega_k e_k for each edge in `edges`."""
    r2 = np.zeros(len(edges), dtype=np.float64)
    for k, e in enumerate(edges):
        err, _, _ = se2_error_and_jacobians(poses[e.i], poses[e.j], e.z)
        r2[k] = float(err.T @ e.info @ err)
    return r2


def solve_l2(graph: PoseGraph) -> SolverResult:
    """Unweighted L2 Pose Graph Optimization (no outlier rejection)."""
    poses, iters = solve_wls(graph, max_iters=30)
    return SolverResult(
        poses=poses,
        loop_weights=np.ones(len(graph.loop_edges), dtype=np.float64),
        iterations=iters,
    )


def solve_gnc_gm(
    graph: PoseGraph,
    chi2_thres: float = 7.815,  # chi2(df=3, alpha=0.05)
    div_factor: float = 1.6,
    max_outer_Steps: int = 64,
) -> SolverResult:
    """
    Graduated Non-Convexity with Geman-McClure kernel (Yang et al., RA-L 2020; GTSAM GncOptimizer).
    Starts from convex L2 (all weights = 1, mu -> inf) and gradually reduces mu -> 1:
        w_k = (mu * c^2 / (r_k^2 + mu * c^2))^2.
    """
    m = len(graph.loop_edges)
    if m == 0:
        return solve_l2(graph)

    weights = np.ones(m, dtype=np.float64)
    poses, total_iters = solve_wls(graph, loop_weights=weights, init_poses=graph.odom_poses, max_iters=15)

    r2 = compute_mahalanobis_sq(poses, graph.loop_edges)
    c2 = float(chi2_thres)
    max_r2 = max(float(np.max(r2)), c2 * 2.0)
    mu = max(2.0 * max_r2 / c2, 4.0)

    for _ in range(max_outer_Steps):
        denom = r2 + mu * c2
        weights = ((mu * c2) / denom) ** 2
        weights = np.clip(weights, 0.0, 1.0)

        poses, it = solve_wls(graph, loop_weights=weights, init_poses=poses, max_iters=6)
        total_iters += it
        r2 = compute_mahalanobis_sq(poses, graph.loop_edges)

        if mu <= 1.0 + 1e-6:
            break
        mu = max(1.0, mu / div_factor)

    # Final binary threshold at w >= 0.5 for hard inlier classification
    final_weights = (weights >= 0.5).astype(np.float64)
    poses, it = solve_wls(graph, loop_weights=final_weights, init_poses=poses, max_iters=15)
    total_iters += it
    return SolverResult(poses=poses, loop_weights=weights, iterations=total_iters)


def _greedy_max_clique(adj: np.ndarray) -> List[int]:
    """
    Multi-start degree-ordered greedy maximum clique on compatibility graph `adj` (M x M bool).
    O(M^3) worst-case.
    """
    m = adj.shape[0]
    if m == 0:
        return []

    degrees = np.sum(adj, axis=1)
    order = np.argsort(-degrees).tolist()
    best_clique: List[int] = []

    for start_v in order:
        if degrees[start_v] + 1 <= len(best_clique):
            break
        clique = [start_v]
        # Candidates compatible with start_v, ordered by degree
        cands = [u for u in order if u != start_v and adj[start_v, u]]
        for u in cands:
            if all(adj[u, c] for c in clique):
                clique.append(u)
        if len(clique) > len(best_clique):
            best_clique = clique

    return best_clique


def solve_pcm(
    graph: PoseGraph,
    chi2_thres: float = 11.345,  # chi2(df=3, alpha=0.01)
) -> SolverResult:
    """
    Pairwise Consistency Maximization (Mangelson et al., ICRA 2018; Kimera-RPGO):
    1. Build pairwise consistency matrix between loop closures (i_a, j_a) and (i_b, j_b) using odometry chains.
    2. Find a large mutually consistent clique greedily.
    3. Solve PGO with only the max-clique loop closures enabled.
    """
    loops = graph.loop_edges
    m = len(loops)
    if m == 0:
        return solve_l2(graph)

    odom = graph.odom_poses
    adj = np.zeros((m, m), dtype=bool)

    # First filter out individual loops that grossly contradict odometry (> 25x chi2)
    indiv_ok = np.ones(m, dtype=bool)
    for a in range(m):
        ea = loops[a]
        err_a, _, _ = se2_error_and_jacobians(odom[ea.i], odom[ea.j], ea.z)
        # Odometry covariance grows with chain length |j - i|
        chain_len = max(1, abs(ea.j - ea.i))
        d2_indiv = float(err_a.T @ (ea.info / chain_len) @ err_a)
        if d2_indiv > chi2_thres * 8.0:
            indiv_ok[a] = False

    for a in range(m):
        if not indiv_ok[a]:
            continue
        ea = loops[a]
        for b in range(a + 1, m):
            if not indiv_ok[b]:
                continue
            eb = loops[b]
            # Cycle: i_a -> j_a (via z_a) -> j_b (via odom) -> i_b (via z_b^{-1}) -> i_a (via odom)
            odom_ja_jb = se2_between(odom[ea.j], odom[eb.j])
            odom_ib_ia = se2_between(odom[eb.i], odom[ea.i])
            cycle = se2_compose(
                se2_compose(ea.z, odom_ja_jb),
                se2_compose(se2_inverse(eb.z), odom_ib_ia),
            )
            # Normalize by inter-loop odometry span
            span = max(1.0, 0.25 * (abs(ea.i - eb.i) + abs(ea.j - eb.j)))
            info_pair = ea.info / span
            d2 = float(cycle.T @ info_pair @ cycle)
            if d2 <= chi2_thres:
                adj[a, b] = True
                adj[b, a] = True

    valid = np.flatnonzero(indiv_ok)
    clique = valid[_greedy_max_clique(adj[np.ix_(valid, valid)])]
    weights = np.zeros(m, dtype=np.float64)
    for idx in clique:
        weights[idx] = 1.0

    poses, iters = solve_wls(graph, loop_weights=weights, init_poses=graph.odom_poses, max_iters=25)
    return SolverResult(poses=poses, loop_weights=weights, iterations=iters)


def solve_taco_ipc(
    graph: PoseGraph,
    odom_scale: float = 4.0,
    chi2_thres: float = 9.348,
    sos_window: int = 6,
) -> SolverResult:
    """
    Local IPC-inspired heuristic, not the official TACO implementation.
    Processes loop closures sequentially in time order of target node `j`, accepts a loop if the optimized
    subgraph satisfies the chi2 consensus check, and periodically runs a residual threshold check on the
    last `sos_window` accepted loops.
    """
    m = len(graph.loop_edges)
    if m == 0:
        return solve_l2(graph)

    # Order incoming loop closures sequentially by arrival node j
    order = sorted(range(m), key=lambda k: (graph.loop_edges[k].j, graph.loop_edges[k].i))
    accepted: Set[int] = set()
    unrevised: List[int] = []
    poses = graph.odom_poses.copy()
    total_iters = 0

    for k in order:
        trial_set = sorted(accepted | {k})
        trial_loops = [graph.loop_edges[idx] for idx in trial_set]
        trial_poses, it = solve_wls(
            graph,
            init_poses=poses,
            active_loops=trial_loops,
            odom_scale=odom_scale,
            max_iters=5,
        )
        total_iters += it

        # Check consensus across trial loop closures
        r2_loops = compute_mahalanobis_sq(trial_poses, trial_loops)
        if float(np.max(r2_loops)) < chi2_thres * odom_scale:
            accepted.add(k)
            unrevised.append(k)
            poses = trial_poses

        # Periodic SOS sanitization over unrevised set
        if len(unrevised) >= sos_window:
            cur_list = sorted(accepted)
            cur_loops = [graph.loop_edges[idx] for idx in cur_list]
            # Relaxed switchable weights on unrevised edges
            r2_cur = compute_mahalanobis_sq(poses, cur_loops)
            for local_i, global_k in enumerate(cur_list):
                if global_k in unrevised and r2_cur[local_i] > chi2_thres * 1.5:
                    accepted.discard(global_k)
            unrevised.clear()
            kept_loops = [graph.loop_edges[idx] for idx in sorted(accepted)]
            poses, it2 = solve_wls(graph, init_poses=graph.odom_poses, active_loops=kept_loops, max_iters=6)
            total_iters += it2

    weights = np.zeros(m, dtype=np.float64)
    for idx in accepted:
        weights[idx] = 1.0
    poses, it_final = solve_wls(graph, loop_weights=weights, init_poses=poses, max_iters=10)
    total_iters += it_final
    return SolverResult(poses=poses, loop_weights=weights, iterations=total_iters)


def solve_ours_spec_mh(
    graph: PoseGraph,
    chi2_thres: float = 11.345,
    max_hypotheses: int = 4,
) -> SolverResult:
    """
    Proposed Theoretical Solver (Ours-SpecMH):
    Identifiability-Aware Multi-Hypothesis PGO under Degeneracy & Structured Outliers.
    1. Builds the pairwise compatibility graph among candidate loops.
    2. Extracts top-K disjoint mutually consistent cliques (hypotheses H_1 ... H_K) instead of
       greedily committing to a single max clique or a single L2 initialization.
    3. Evaluates each hypothesis H_k using an heuristic score that penalizes
       trajectory deformations aligned with the degenerate Fisher subspace (where longitudinal
       information was downweighted by anisotropy, allowing lattice-shifted false cliques to hide).
    """
    loops = graph.loop_edges
    m = len(loops)
    if m == 0:
        return solve_l2(graph)

    odom = graph.odom_poses
    adj = np.zeros((m, m), dtype=bool)
    indiv_ok = np.ones(m, dtype=bool)

    for a in range(m):
        ea = loops[a]
        err_a, _, _ = se2_error_and_jacobians(odom[ea.i], odom[ea.j], ea.z)
        chain_len = max(1, abs(ea.j - ea.i))
        d2_indiv = float(err_a.T @ (ea.info / chain_len) @ err_a)
        if d2_indiv > chi2_thres * 8.0:
            indiv_ok[a] = False

    for a in range(m):
        if not indiv_ok[a]:
            continue
        ea = loops[a]
        for b in range(a + 1, m):
            if not indiv_ok[b]:
                continue
            eb = loops[b]
            odom_ja_jb = se2_between(odom[ea.j], odom[eb.j])
            odom_ib_ia = se2_between(odom[eb.i], odom[ea.i])
            cycle = se2_compose(
                se2_compose(ea.z, odom_ja_jb),
                se2_compose(se2_inverse(eb.z), odom_ib_ia),
            )
            span = max(1.0, 0.25 * (abs(ea.i - eb.i) + abs(ea.j - eb.j)))
            d2 = float(cycle.T @ (ea.info / span) @ cycle)
            if d2 <= chi2_thres:
                adj[a, b] = True
                adj[b, a] = True

    # Extract up to K disjoint consistent cliques (competing modes)
    remaining = set(np.where(indiv_ok)[0].tolist())
    hypotheses: List[List[int]] = []
    for _ in range(max_hypotheses):
        if not remaining:
            break
        rem_list = sorted(remaining)
        sub_adj = adj[np.ix_(rem_list, rem_list)]
        local_clique = _greedy_max_clique(sub_adj)
        if len(local_clique) < 2:
            break
        global_clique = [rem_list[idx] for idx in local_clique]
        hypotheses.append(global_clique)
        for idx in global_clique:
            remaining.discard(idx)

    if not hypotheses:
        return solve_gnc_gm(graph)

    # Isotropic (degeneracy-completed) odometry information matrix for scoring:
    # Structured lattice outliers hide in the degenerate longitudinal direction (small eigval of e.info),
    # whereas under isotropic stiffness (max translational information = e.info[1, 1]) their
    # required corridor stretching exposes large energy.
    best_score = float("inf")
    best_poses = odom.copy()
    best_weights = np.zeros(m, dtype=np.float64)
    total_iters = 0
    max_clique_size = max(len(h) for h in hypotheses)

    for h_clique in hypotheses:
        if len(h_clique) < max(2, int(0.45 * max_clique_size)):
            continue
        w = np.zeros(m, dtype=np.float64)
        for idx in h_clique:
            w[idx] = 1.0
        poses_h, it = solve_wls(graph, loop_weights=w, init_poses=odom, max_iters=12)
        total_iters += it

        # Compute isotropic odometry deformation energy (isotropic proxy)
        iso_odom_energy = 0.0
        for e in graph.odom_edges:
            err, _, _ = se2_error_and_jacobians(poses_h[e.i], poses_h[e.j], e.z)
            iso_info = np.diag([e.info[1, 1], e.info[1, 1], e.info[2, 2]])
            iso_odom_energy += float(err.T @ iso_info @ err)

        loop_r2 = compute_mahalanobis_sq(poses_h, [loops[idx] for idx in h_clique])
        mean_loop_r2 = float(np.mean(loop_r2)) if len(loop_r2) > 0 else 0.0

        # Heuristic score per supported loop constraint
        score = (iso_odom_energy / len(graph.odom_edges)) + 0.5 * mean_loop_r2 - 0.15 * len(h_clique)
        if score < best_score:
            best_score = score
            best_poses = poses_h
            best_weights = w

    return SolverResult(poses=best_poses, loop_weights=best_weights, iterations=total_iters)
