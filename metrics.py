"""Evaluation metrics and observability / Fisher-nullspace ambiguity score for Direction A."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Tuple
import numpy as np

from graph import Edge, PoseGraph, se2_error_and_jacobians


@dataclass
class EvalMetrics:
    ate_rmse: float
    success: bool
    inlier_recall: float
    outlier_precision: float  # fraction of accepted loops that are true inliers
    false_positive_rate: float  # fraction of outliers wrongly accepted


def compute_ate_rmse(gt_poses: np.ndarray, est_poses: np.ndarray) -> float:
    """
    Compute SE(2) Umeyama-aligned translational RMSE (m) between ground-truth and estimated poses.
    """
    p_gt = gt_poses[:, :2]
    p_est = est_poses[:, :2]

    mu_gt = np.mean(p_gt, axis=0)
    mu_est = np.mean(p_est, axis=0)
    X = p_est - mu_est
    Y = p_gt - mu_gt

    H = X.T @ Y
    U, _, Vt = np.linalg.svd(H)
    R = Vt.T @ U.T
    if np.linalg.det(R) < 0:
        Vt[-1, :] *= -1
        R = Vt.T @ U.T
    t = mu_gt - (R @ mu_est)

    aligned = (p_est @ R.T) + t
    errors = np.linalg.norm(aligned - p_gt, axis=1)
    return float(np.sqrt(np.mean(errors**2)))


def evaluate_solution(
    graph: PoseGraph,
    est_poses: np.ndarray,
    loop_weights: np.ndarray,
    ate_success_thres: float = 0.50,
) -> EvalMetrics:
    ate = compute_ate_rmse(graph.gt_poses, est_poses)
    is_out = np.array([e.is_outlier for e in graph.loop_edges], dtype=bool)
    accepted = loop_weights >= 0.5

    n_in = int(np.sum(~is_out))
    n_out = int(np.sum(is_out))

    tp = int(np.sum(accepted & (~is_out)))
    fp = int(np.sum(accepted & is_out))

    inlier_recall = float(tp / n_in) if n_in > 0 else 1.0
    precision = float(tp / (tp + fp)) if (tp + fp) > 0 else 0.0
    fpr = float(fp / n_out) if n_out > 0 else 0.0

    return EvalMetrics(
        ate_rmse=ate,
        success=(ate <= ate_success_thres),
        inlier_recall=inlier_recall,
        outlier_precision=precision,
        false_positive_rate=fpr,
    )


def compute_ambiguity_spectrum(
    graph: PoseGraph,
    nullspace_dim: int = 6,
) -> Tuple[np.ndarray, float]:
    """
    Heuristic projection of the raw edge gradient b onto the bottom eigenvectors
    of the anchored odometry Hessian. These generally have positive eigenvalues.
    Return scores ||N.T b|| / ||b|| and the ratio of the last retained eigenvalue
    to the largest non-anchor eigenvalue (excluding three stiff prior modes).
    """
    poses = graph.odom_poses
    n = graph.n_nodes
    dim = 3 * n
    H_odom = np.zeros((dim, dim), dtype=np.float64)
    H_odom[:3, :3] += np.eye(3) * 1e6

    for e in graph.odom_edges:
        _, J_i, J_j = se2_error_and_jacobians(poses[e.i], poses[e.j], e.z)
        si = slice(3 * e.i, 3 * e.i + 3)
        sj = slice(3 * e.j, 3 * e.j + 3)
        H_odom[si, si] += J_i.T @ e.info @ J_i
        H_odom[si, sj] += J_i.T @ e.info @ J_j
        H_odom[sj, si] += J_j.T @ e.info @ J_i
        H_odom[sj, sj] += J_j.T @ e.info @ J_j

    eigvals, eigvecs = np.linalg.eigh(H_odom)
    # Lowest-information modes (excluding anchored modes at top)
    N_basis = eigvecs[:, :nullspace_dim]  # (dim, nullspace_dim)

    scores = np.zeros(len(graph.loop_edges), dtype=np.float64)
    for k, e in enumerate(graph.loop_edges):
        err, J_i, J_j = se2_error_and_jacobians(poses[e.i], poses[e.j], e.z)
        b_k = np.zeros(dim, dtype=np.float64)
        si = slice(3 * e.i, 3 * e.i + 3)
        sj = slice(3 * e.j, 3 * e.j + 3)
        b_k[si] = J_i.T @ e.info @ err
        b_k[sj] = J_j.T @ e.info @ err
        norm_b = float(np.linalg.norm(b_k))
        if norm_b > 1e-12:
            proj = N_basis.T @ b_k
            scores[k] = float(np.linalg.norm(proj) / norm_b)

    return scores, float(eigvals[nullspace_dim - 1] / max(eigvals[-4], 1e-12))
