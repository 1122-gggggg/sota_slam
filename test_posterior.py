import unittest
from itertools import product
import numpy as np
from bridge_posterior import Bridge, coverage_band
from coverage_limit import theta_interval, cover_cap
from lattice import aperture_stats
from conditional import conditional_rule


def brute_force(y, sd, tau):
    C = np.diag(np.square(sd)) + tau**2
    Q = np.linalg.inv(C)
    offsets = np.array(list(product(range(-6,7), repeat=len(sd))))
    center = np.rint(y / 4).astype(int)
    residual = y[:,None,:] - 4*(center[:,None,:] + offsets)
    energy = np.sum((residual @ Q)*residual, axis=2)
    arg = np.argmin(energy, axis=1)
    weights = np.exp(-.5*(energy-energy.min(axis=1, keepdims=True)))
    return center + offsets[arg], 1 - 1/weights.sum(axis=1)


class BridgeChecks(unittest.TestCase):
    def test_direct_lattice(self):
        rng = np.random.default_rng(412)
        for sd, tau in [([.65,.65],1.), ([.23,.57,.94],1.2),
                        ([.9,.8,.5],.06), ([.65,.65,.65],1.6)]:
            y = rng.uniform(-11,11,(96,len(sd)))
            k, q = Bridge(sd,tau).score(y)
            expected, risk = brute_force(y,sd,tau)
            np.testing.assert_array_equal(k,expected)
            np.testing.assert_allclose(q, risk, rtol=0, atol=2e-11)

    def test_noise_floor(self):
        for m in (1,12,16,17,20,28,48,49,76):
            lo,hi = theta_interval(m,.85,1.2)
            model = Bridge([.85]*m,1.2)
            score = float(model.score(np.zeros(m))[1][0])
            self.assertLess(abs(score - (1-2/(lo+hi))), 2e-11)
            self.assertEqual(hi<1/.99, 17<=m<=48)
            cap = cover_cap(m,(.85/4)**2,.3**2,.01,lo)
            self.assertLess(cap,3e-16)
            self.assertEqual(cap>0,17<=m<=48)

    def test_period_and_permutation(self):
        rng = np.random.default_rng(418)
        sd = rng.uniform(.15,.9,12)
        y = rng.normal(size=(200,12))
        k = rng.integers(-20,20,y.shape)
        order = rng.permutation(12)
        a, q = Bridge(sd,1.1).score(y)
        b, p = Bridge(sd[order],1.1).score((y+4*k)[:,order])
        np.testing.assert_array_equal(b,(a+k)[:,order])
        np.testing.assert_allclose(p,q,rtol=0,atol=1e-11)

    def test_one_dimension(self):
        rng = np.random.default_rng(816)
        C = 1.1**2+.26**2
        model = Bridge([.26],1.1)
        rule = conditional_rule([[C]])
        y = rng.normal(0,np.sqrt(C),(24000,1))
        band = coverage_band(model.score(y)[1])
        optimum = aperture_stats(rule.radii[0],np.sqrt(C)/4)[0]
        self.assertLessEqual(band['lower'],optimum)
        self.assertGreaterEqual(band['upper'],optimum)
        self.assertLess(band['upper']-band['lower'],.1)

    def test_ties_and_empty(self):
        with self.assertRaises(ValueError):
            coverage_band([])
        for q in [0.,.8]:
            b=coverage_band(np.repeat(q,1000))
            self.assertEqual(b['estimate'],float(q==0.))
            self.assertLessEqual(b['lower'],b['upper'])
        with self.assertRaises(ValueError):
            Bridge([1.,-1.],1.)


if __name__ == "__main__":
    unittest.main()
