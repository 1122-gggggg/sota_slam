import unittest
import theory_check as theory
import numpy as np
from paired_check import matched_pair
from graph import se2_error_and_jacobians, rot2d
from solvers import _linearize, solve_wls


class Checks(unittest.TestCase):
    def test_vectorized_jacobian(self):
        g, _ = matched_pair(1000, 5)
        edges = g.odom_edges + g.loop_edges
        i, j = np.array([(e.i, e.j) for e in edges]).T
        err, J = _linearize(g.odom_poses, i, j, np.stack([e.z for e in edges]))
        for k, e in enumerate(edges):
            r, A, B = se2_error_and_jacobians(g.odom_poses[e.i], g.odom_poses[e.j], e.z)
            np.testing.assert_allclose(err[k], r, atol=1e-12)
            np.testing.assert_allclose(J[k], np.hstack([A, B]), atol=1e-12)

    def test_weighted_step(self):
        g, _ = matched_pair(1000, 5)
        w = np.linspace(0, 1, len(g.loop_edges))
        x = g.odom_poses
        H, b = np.eye(x.size)*1e-4, np.zeros(x.size)
        H[:3, :3] += 1e8 * np.eye(3)
        for e, scale in zip(g.odom_edges + g.loop_edges, np.r_[np.ones(len(g.odom_edges)), w]):
            r, A, B = se2_error_and_jacobians(x[e.i], x[e.j], e.z)
            J = np.zeros((3, x.size))
            J[:, 3*e.i:3*e.i+3] = A
            J[:, 3*e.j:3*e.j+3] = B
            H += scale * (J.T @ e.info @ J)
            b += scale * (J.T @ e.info @ r)
        target = x - np.linalg.solve(H, b).reshape(-1, 3)
        target[:, 2] = (target[:, 2] + np.pi) % (2 * np.pi) - np.pi
        actual, _ = solve_wls(g, w, max_iters=1)
        np.testing.assert_allclose(actual, target, atol=1e-9)

    def test_matched_edges(self):
        g, h = matched_pair(1000, 5)
        self.assertEqual(len(g.loop_edges), 27)
        flipped = 0
        for e, f in zip(g.loop_edges, h.loop_edges):
            self.assertEqual((e.i, e.j), (f.i, f.j))
            self.assertTrue(e.i < g.revisit_start <= e.j)
            self.assertGreaterEqual(e.j - e.i, 12)
            shift = rot2d(g.gt_poses[e.i, 2]) @ (e.z[:2] - f.z[:2])
            changed = f.cluster_id == 2
            np.testing.assert_allclose(shift, [8. * changed, 0.], atol=1e-12)
            self.assertEqual(e.z[2], f.z[2])
            flipped += int(changed)
        self.assertEqual(flipped, 5)

    def test_identifiability(self):
        A = np.ones((4, 1))
        self.assertAlmostEqual(theory.separation(A, np.ones(4)), 0.)
        self.assertAlmostEqual(theory.separation(A, np.array([1., -1., 1., -1.])), 2.)
        self.assertAlmostEqual(theory.error_rate(0), .5)
        r = theory.two_pass(16, 4., .04, 4., np.random.default_rng(2026))
        self.assertLess(abs(r["observed"] - r["predicted"]), .015)


if __name__ == "__main__":
    unittest.main()
