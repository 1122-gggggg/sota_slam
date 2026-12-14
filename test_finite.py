import unittest
from math import erf, exp, log, sqrt
import numpy as np
from critical_audit import RayAudit
from finite_range import (audit_gates, check, critical_check, critical_scale,
                          gate_design, sandwich)


class FiniteRangeTests(unittest.TestCase):
    def test_counterexample_by_normal_cdf(self):
        sd, alpha = .34, .01
        a = sandwich(1,sd,alpha)["scale_high"]
        x, log_width = gate_design(1,sd,alpha,a)
        w = np.exp(log_width)
        def cdf(y):
            return .5 * (1 + erf(y/(sqrt(2)*sd)))
        p = np.array([[cdf(c+h-k)-cdf(c-h-k) for c,h in zip(x,w)] for k in (-1,0,1)])
        self.assertTrue(np.all(p.sum(axis=1)>0))
        risks = 1 - p.diagonal()/p.sum(axis=1)
        self.assertTrue(np.all(risks < alpha))
        q = audit_gates(1,sd,alpha,a)
        self.assertAlmostEqual(risks.max(),q['max_risk'],places=11)
        self.assertAlmostEqual(log(p.sum(axis=1).min()),q['log_min_coverage'],places=11)

    def test_three_state_duality(self):
        from three_state import certify
        r = certify()
        self.assertLess(r['gap'],1e-8)
        self.assertLessEqual(max(r['center_risk'],r['outer_risk']),.01)
        self.assertGreater(r['lower'],.30837)
        self.assertLess(r['upper'],.30838)
        x = np.linspace(-4,4,20001)
        p = np.exp(-.5*((x[:,None]-np.array([-1,0,1]))/.34)**2)
        w = np.array([r['v'],r['u'],r['v']])
        scores = p[:,1,None]+(p*w)/.99-(p@w)[:,None]
        winner = np.argmax(np.column_stack([scores,np.zeros(len(x))]),axis=1)
        expected = np.where(abs(x)<r['center_cutoff'],1,np.where(
            abs(x)>r['tail_cutoff'],np.where(x>0,2,0),3))
        np.testing.assert_array_equal(winner,expected)

    def test_multiple_sd_levels(self):
        for sd, alpha in ((.34,.01),(.5,.03),(.9,.2),(.26,.0001)):
            for L in (1,3,8,20):
                row = sandwich(L,sd,alpha)
                audit = audit_gates(L,sd,alpha,row['scale_high'])
                fine = audit_gates(L,sd,alpha,row['scale_high'],32)
                self.assertLess(abs(audit["max_risk"]-fine["max_risk"]),1e-10)
                self.assertLess(audit['max_risk'],alpha)
                self.assertLessEqual(row['log_lower'],audit['log_min_coverage'])
                self.assertLessEqual(audit['log_min_coverage'],row['log_upper'])
        with self.assertRaises(ValueError):
            critical_scale(.1,.1)

    def test_limit(self):
        data = check()
        row = data['rows'][-1]
        self.assertLess(row['rate_lower'],data['limit_rate'])
        self.assertLess(data['limit_rate'],row['rate_upper'])
        self.assertLess(row['rate_upper']-row['rate_lower'],.004)
        for r in data["at_floor"]:
            if 'coverage' in r:
                self.assertLess(r['max_risk'],r['target'])
                self.assertLessEqual(r['lower'],r['coverage'])
                self.assertLessEqual(r['coverage'],r['upper'])

    def test_critical_rate(self):
        for sd in (.3,.5,.8):
            a,b = [critical_check(i,sd) for i in (256,512)]
            self.assertLess(abs(b['upper']/a['upper']-.5),.025)
            self.assertLess(abs(b['lower']/a['lower']-.5),.001)

    def test_continuous_frontier(self):
        for C in ([[.34**2]],[[.11,.04],[.04,.09]],[[.10,-.055],[-.055,.12]]):
            model = RayAudit(C,angles=64)
            wide,narrow = [model.solve(x) for x in (1.e-6,1.e-8)]
            exponent = log(wide['coverage']/narrow['coverage'])/log(100.)
            self.assertAlmostEqual(exponent,len(C)/2,places=4)
            self.assertLess(abs(narrow['ratio']-1),1e-5)
            self.assertLess(narrow['coverage'],narrow['cap'])


if __name__ == "__main__":
    unittest.main()
