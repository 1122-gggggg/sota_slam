"""SE(2) Pose Graph data structures, Lie algebra utilities, and warehouse generator."""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import List, Tuple
import math
import numpy as np


def wrap_angle(theta: float | np.ndarray) -> float | np.ndarray:
    """Wrap angle(s) to (-pi, pi]."""
    return (theta + np.pi) % (2.0 * np.pi) - np.pi


def rot2d(theta: float) -> np.ndarray:
    c, s = math.cos(theta), math.sin(theta)
    return np.array([[c, -s], [s, c]], dtype=np.float64)


def se2_compose(x_i: np.ndarray, x_j: np.ndarray) -> np.ndarray:
    """x_i (+) x_j in SE(2): [x, y, theta]."""
    R_i = rot2d(float(x_i[2]))
    t = x_i[:2] + R_i @ x_j[:2]
    th = float(wrap_angle(x_i[2] + x_j[2]))
    return np.array([t[0], t[1], th], dtype=np.float64)


def se2_inverse(x: np.ndarray) -> np.ndarray:
    """x^{-1} in SE(2)."""
    R_T = rot2d(-float(x[2]))
    t = -(R_T @ x[:2])
    return np.array([t[0], t[1], float(wrap_angle(-x[2]))], dtype=np.float64)


def se2_between(x_i: np.ndarray, x_j: np.ndarray) -> np.ndarray:
    """h(x_i, x_j) = x_i^{-1} * x_j in SE(2)."""
    R_iT = rot2d(-float(x_i[2]))
    dt = R_iT @ (x_j[:2] - x_i[:2])
    dth = float(wrap_angle(x_j[2] - x_i[2]))
    return np.array([dt[0], dt[1], dth], dtype=np.float64)


def se2_error_and_jacobians(
    x_i: np.ndarray, x_j: np.ndarray, z_ij: np.ndarray
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Compute residual e_ij(x_i, x_j) = R(z_th)^T (R(th_i)^T (t_j - t_i) - z_t), wrap(th_j - th_i - z_th)
    i.e. z_ij^{-1} * (x_i^{-1} * x_j), plus analytic 3x3 Jacobians J_i = de/dx_i, J_j = de/dx_j.
    """
    th_i = float(x_i[2])
    th_j = float(x_j[2])
    z_th = float(z_ij[2])

    R_iT = rot2d(-th_i)
    R_zT = rot2d(-z_th)
    dt_world = x_j[:2] - x_i[:2]
    dt_local = R_iT @ dt_world

    e_t = R_zT @ (dt_local - z_ij[:2])
    e_th = float(wrap_angle(th_j - th_i - z_th))
    e = np.array([e_t[0], e_t[1], e_th], dtype=np.float64)

    # d(R(-th_i))/d(th_i) = [[-sin(th_i), cos(th_i)], [-cos(th_i), -sin(th_i)]]
    c_i, s_i = math.cos(th_i), math.sin(th_i)
    dRiT_dthi = np.array([[-s_i, c_i], [-c_i, -s_i]], dtype=np.float64)
    de_t_dthi = R_zT @ (dRiT_dthi @ dt_world)

    J_i = np.zeros((3, 3), dtype=np.float64)
    J_i[:2, :2] = -R_zT @ R_iT
    J_i[:2, 2] = de_t_dthi
    J_i[2, 2] = -1.0

    J_j = np.zeros((3, 3), dtype=np.float64)
    J_j[:2, :2] = R_zT @ R_iT
    J_j[2, 2] = 1.0

    return e, J_i, J_j


@dataclass
class Edge:
    i: int
    j: int
    z: np.ndarray  # [dx, dy, dtheta]
    info: np.ndarray  # 3x3 information matrix
    kind: str = "odom"  # "odom" | "loop"
    is_outlier: bool = False
    cluster_id: int = 0  # 0 = inlier, >0 = structured clique id, -1 = random outlier

    def copy(self) -> "Edge":
        return Edge(
            i=self.i,
            j=self.j,
            z=self.z.copy(),
            info=self.info.copy(),
            kind=self.kind,
            is_outlier=self.is_outlier,
            cluster_id=self.cluster_id,
        )


@dataclass
class PoseGraph:
    n_nodes: int
    gt_poses: np.ndarray  # (N, 3)
    odom_poses: np.ndarray  # (N, 3) dead-reckoned initialization
    odom_edges: List[Edge] = field(default_factory=list)
    loop_edges: List[Edge] = field(default_factory=list)
    aisle_spacing: float = 4.0
    revisit_start: int | None = None

    def copy(self) -> "PoseGraph":
        return PoseGraph(
            n_nodes=self.n_nodes,
            gt_poses=self.gt_poses.copy(),
            odom_poses=self.odom_poses.copy(),
            odom_edges=[e.copy() for e in self.odom_edges],
            loop_edges=[e.copy() for e in self.loop_edges],
            aisle_spacing=self.aisle_spacing,
            revisit_start=self.revisit_start,
        )


def make_info_matrix(
    sigma_xy: float,
    sigma_th: float,
    degeneracy_anisotropy: float = 1.0,
) -> np.ndarray:
    """
    Build 3x3 information matrix in local frame.
    degeneracy_anisotropy >= 1.0 downweights longitudinal (x, along-corridor) Fisher info
    by 1 / degeneracy_anisotropy^2 to model corridor/planar feature-poor degeneracy.
    """
    info_x = 1.0 / ((sigma_xy * degeneracy_anisotropy) ** 2)
    info_y = 1.0 / (sigma_xy**2)
    info_th = 1.0 / (sigma_th**2)
    return np.diag([info_x, info_y, info_th])


def generate_warehouse_graph(
    n_aisles: int = 3,
    aisle_length: int = 10,
    aisle_spacing: float = 4.0,
    step_size: float = 1.0,
    odom_sigma_xy: float = 0.03,
    odom_sigma_th: float = 0.012,
    loop_sigma_xy: float = 0.04,
    loop_sigma_th: float = 0.015,
    degeneracy_anisotropy: float = 5.0,
    n_inlier_loops: int = 16,
    seed: int = 42,
) -> PoseGraph:
    """
    Generate a multi-pass repetitive warehouse trajectory with true loop closures.
    The robot snakes through `n_aisles` parallel corridors along +x / -x (spacing `aisle_spacing` in y),
    then performs a cross-aisle return pass that revisits the same aisle locations and creates true loops.
    """
    rng = np.random.default_rng(seed)
    poses: List[np.ndarray] = []

    # Pass 1: lawnmower boustrophedon across aisles
    for a in range(n_aisles):
        y = a * aisle_spacing
        if a % 2 == 0:
            xs = [k * step_size for k in range(aisle_length)]
            th = 0.0
        else:
            xs = [(aisle_length - 1 - k) * step_size for k in range(aisle_length)]
            th = math.pi
        for x in xs:
            poses.append(np.array([x, y, th], dtype=np.float64))
        # connector along y to next aisle
        if a < n_aisles - 1:
            x_end = xs[-1]
            n_conn = max(1, int(round(aisle_spacing / step_size)))
            for c in range(1, n_conn):
                poses.append(
                    np.array([x_end, y + c * (aisle_spacing / n_conn), math.pi / 2.0], dtype=np.float64)
                )

    pass1_end = len(poses)

    # Pass 2: revisit aisles in reverse order so robot re-observes earlier aisles after long open-loop travel
    for a in range(n_aisles - 1, -1, -1):
        y = a * aisle_spacing
        if a % 2 == 0:
            xs = [k * step_size for k in range(0, aisle_length, 2)]
            th = 0.0
        else:
            xs = [(aisle_length - 1 - k) * step_size for k in range(0, aisle_length, 2)]
            th = math.pi
        for x in xs:
            poses.append(np.array([x, y, th], dtype=np.float64))

    gt_poses = np.vstack(poses)
    n_nodes = gt_poses.shape[0]

    # Build noisy odometry and dead-reckoned trajectory
    odom_info = make_info_matrix(
        odom_sigma_xy, odom_sigma_th, degeneracy_anisotropy=degeneracy_anisotropy
    )
    odom_edges: List[Edge] = []
    odom_poses = np.zeros_like(gt_poses)
    odom_poses[0] = gt_poses[0].copy()

    for i in range(n_nodes - 1):
        z_true = se2_between(gt_poses[i], gt_poses[i + 1])
        # Anisotropic corridor noise: larger along-corridor (x) uncertainty when degenerate
        noise = np.array(
            [
                rng.normal(0.0, odom_sigma_xy * degeneracy_anisotropy),
                rng.normal(0.0, odom_sigma_xy),
                rng.normal(0.0, odom_sigma_th),
            ],
            dtype=np.float64,
        )
        z_noisy = se2_compose(z_true, noise)
        odom_edges.append(Edge(i=i, j=i + 1, z=z_noisy, info=odom_info.copy(), kind="odom"))
        odom_poses[i + 1] = se2_compose(odom_poses[i], z_noisy)

    # True inlier loop closures between Pass 1 and Pass 2 (and nearby same-aisle revisits)
    loop_info = make_info_matrix(loop_sigma_xy, loop_sigma_th, degeneracy_anisotropy=1.0)
    candidate_pairs: List[Tuple[int, int]] = []
    for i in range(pass1_end):
        for j in range(pass1_end, n_nodes):
            dist = float(np.linalg.norm(gt_poses[i, :2] - gt_poses[j, :2]))
            if dist <= 1.25 * step_size and abs(i - j) >= 12:
                candidate_pairs.append((i, j))

    rng.shuffle(candidate_pairs)
    selected_pairs = candidate_pairs[: min(n_inlier_loops, len(candidate_pairs))]
    selected_pairs.sort()

    loop_edges: List[Edge] = []
    for i, j in selected_pairs:
        z_true = se2_between(gt_poses[i], gt_poses[j])
        noise = np.array(
            [
                rng.normal(0.0, loop_sigma_xy),
                rng.normal(0.0, loop_sigma_xy),
                rng.normal(0.0, loop_sigma_th),
            ],
            dtype=np.float64,
        )
        z_noisy = se2_compose(z_true, noise)
        loop_edges.append(
            Edge(
                i=i,
                j=j,
                z=z_noisy,
                info=loop_info.copy(),
                kind="loop",
                is_outlier=False,
                cluster_id=0,
            )
        )

    return PoseGraph(
        n_nodes=n_nodes,
        gt_poses=gt_poses,
        odom_poses=odom_poses,
        odom_edges=odom_edges,
        loop_edges=loop_edges,
        aisle_spacing=aisle_spacing,
        revisit_start=pass1_end,
    )
