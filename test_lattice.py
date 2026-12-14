import unittest
from lattice_check import observations, pack, matched_pair, np
from conditional import conditional_rule, risk_floor_bounds, bounded_bridge_rule
from lattice import aperture_stats
from itertools import product


class LatticeTests(unittest.TestCase):
    def test_lattice_sum_against_enumeration(self):
        for correlation in (-.7, 0., .6, .95):
            C = np.array([[1., correlation], [correlation, 1.]])
            points = np.array(list(product(range(-9, 10), repeat=2)))
            Q = np.linalg.inv(C) * 16
            exact = 1 - 1/np.exp(-.5*np.sum((points@Q)*points, axis=1)).sum()
            lower, upper = risk_floor_bounds(C)
            self.assertLessEqual(lower, exact + 1e-12)
            self.assertLessEqual(exact, upper + 1e-12)

    def test_integral_equivariance(self):
        rng = np.random.default_rng(831)
        m = 8
        rule = conditional_rule(.65**2*np.eye(m)+1.)
        y = rng.normal(size=(5000,m))
        k = rng.integers(-6, 7, y.shape)
        a, valid = rule.decide(y)
        b, same = rule.decide(y + 4*k)
        self.assertGreater(valid.sum(), 0)
        self.assertLess(valid.sum(), len(valid))
        np.testing.assert_array_equal(valid, same)
        np.testing.assert_array_equal(b[valid], (a+k)[valid])
        np.testing.assert_array_equal(rule.inverse @ rule.basis, np.eye(m))

    def test_scalar_oracle(self):
        for s in (.1, .25, .30, .45):
            rule = conditional_rule([[s*s]], period=1.)
            c, f = aperture_stats(rule.radii[0], s)
            self.assertAlmostEqual(rule.oracle_coverage, c, places=8)
            self.assertLessEqual(f, .01*c + 1e-14)
            self.assertAlmostEqual(rule.coverage_floor, c)

    def test_feasibility_change(self):
        C = .65**2*np.eye(12)+1.2**2
        self.assertLess(risk_floor_bounds(C)[1], .01)
        self.assertGreater(conditional_rule(C).coverage_floor, .01)
        C = .85**2*np.eye(12)+1.2**2
        self.assertGreater(risk_floor_bounds(C)[0], .01)
        self.assertIsNone(conditional_rule(C).risk_bound)

    def test_upper_bridge(self):
        L = np.eye(12)*.15**2
        high = bounded_bridge_rule(L, 1.2)
        low = bounded_bridge_rule(L, .5)
        np.testing.assert_allclose(high.factor[:, :-1], low.factor[:, :-1], atol=1e-12)
        for t in np.linspace(0., 1.2, 51):
            s = np.sqrt(t*t+.15**2/12)/4
            c, f = aperture_stats(high.radii[-1], s)
            self.assertLessEqual(f/c, .01+1e-12)
        self.assertGreater(low.coverage_floor, high.coverage_floor)

    def test_no_metadata_and_permutation(self):
        g, _ = matched_pair(30000, 5)
        loops = pack(g.loop_edges)
        y, C = observations(g.odom_poses, pack(g.odom_edges), loops)
        order = np.random.default_rng(38).permutation(len(y))
        h, D = observations(g.odom_poses, pack(g.odom_edges), [loops[i] for i in order])
        np.testing.assert_allclose(h, y[order])
        np.testing.assert_allclose(D, C[np.ix_(order, order)], atol=1e-12)
        self.assertGreater(np.linalg.eigvalsh(C)[0], 0)

    def test_product_bound_direct_sum(self):
        # Integrate all accepted cells in dimension two. A wrong first integer
        # displaces the window of the second by L21/L11 times that integer.
        from math import erf, sqrt
        rule = conditional_rule([[1., .55], [.55, 1.]], tree=False)
        L, r = rule.factor, rule.radii
        def mass(x, w, s):
            return .5*(erf((x+w)/(sqrt(2)*s))-erf((x-w)/(sqrt(2)*s)))
        cells = {(i,j): mass(i,r[0],L[0,0])*mass(j-i*L[1,0]/L[0,0],r[1],L[1,1])
                 for i,j in product(range(-8,9), repeat=2)}
        coverage = sum(cells.values())
        self.assertAlmostEqual(cells[0,0], rule.success_floor)
        self.assertGreaterEqual(coverage + 1e-12, rule.coverage_floor)
        self.assertLessEqual(1-cells[0,0]/coverage, rule.risk_bound+1e-12)


if __name__ == "__main__":
    unittest.main()
