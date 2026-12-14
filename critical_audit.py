"""Independent low-dimensional checks of the Gaussian decision-volume law.

Direct integration of D-sublevel sets on rays. The numerical optimizer never
uses the predicted curvature or the asymptotic radius.
"""
from itertools import product
from math import gamma, pi
from pathlib import Path
from time import perf_counter
import os
import json
for key in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS"):
    os.environ[key] = "1"
import numpy as np


class RayAudit:
    def __init__(self, C, angles=128, nodes=12, radius=4):
        C = np.asarray(C,dtype=float)
        m = len(C)
        self.m = m
        if m == 1:
            rays = np.array([[1.]])
        elif m == 2:
            t = np.arange(angles)*pi/angles
            rays = np.column_stack([np.cos(t),np.sin(t)])
        else:
            raise ValueError("Use one or two dimensions")
        Q = np.linalg.inv(C)
        v = np.array(list(product(range(-radius,radius+1),repeat=m)))
        v = v[:len(v)//2]  # one representative per +/- pair
        B = v@Q
        weights = np.exp(-.5*np.sum(B*v,axis=1))
        self.theta = 1+2*weights.sum()
        # Drop only negligible terms in the small-radius integration.
        keep = weights>1.e-30
        self.lin = (rays @ B[keep].T)
        self.weights = weights[keep]
        self.q = np.sum((rays @ Q)*rays,axis=1)
        self.unit = pi**(m/2)/gamma(1+m/2)
        self.peak = (2*pi)**(-m/2)/np.sqrt(np.linalg.det(C))
        M = (B.T*weights) @ B
        self.constant = (self.theta*self.peak*self.unit/np.sqrt(np.linalg.det(M))
                         *((m+2)/m)**(m/2))
        z,w = np.polynomial.legendre.leggauss(nodes)
        self.z,self.w = (z+1)/2,w/2
        self.cap = .24
        self.hi = float(np.min(self.excess(np.full(len(rays),self.cap))))

    def excess(self,r):
        # D - Theta, evaluated without cancellation at the origin.
        return (4*np.sinh(.5*r[...,None]*self.lin)**2) @ self.weights

    def integrate(self, h):
        r = np.full(len(self.q),self.cap)
        # Along a ray, D is increasing and convex. Newton steps from outside.
        for _ in range(36):
            x = r[:,None]*self.lin
            val = (4*np.sinh(.5*x)**2) @ self.weights
            grad = (2*np.sinh(x)*self.lin) @ self.weights
            step = (val-h)/grad
            r -= step
            if np.max(np.abs(step)) < 2e-14:
                break
        if np.max(np.abs(self.excess(r)/h-1))>1e-8 or max(r)>.25:
            raise ArithmeticError("Root outside the small MAP cell")
        s = r*self.z[:,None]
        phi = self.peak*np.exp(-.5*self.q*s*s)
        weights = self.m*self.unit/len(r) * self.w[:,None]*r*s**(self.m-1)*phi
        f = weights.sum()
        extra = (weights*self.excess(s)).sum()
        return extra/f, self.theta*f+extra

    def solve(self,delta):
        lo,hi = delta, self.hi
        if delta <= 0 or hi<=lo or self.integrate(hi)[0]<=delta:
            raise ValueError("Use a positive slack within the local regime")
        for _ in range(56):
            h = .5*(hi+lo)
            gap, c = self.integrate(h)
            if abs(gap-delta)<delta*2e-10:
                break
            if gap>delta:
                hi = h
            else:
                lo = h
        leading = self.constant*delta**(self.m/2)
        return dict(delta=delta, gap=float(gap), coverage=float(c),
                    leading=float(leading), ratio=float(c/leading),
                    cap=float(leading*(self.theta+delta)/self.theta))


def run():
    out=[]
    for C in ([[.34**2]], [[.11,.04],[.04,.09]], [[.10,-.055],[-.055,.12]]):
        model = RayAudit(C)
        values = [model.solve(10.**-j) for j in range(3,9)]
        check = RayAudit(C,angles=256,nodes=20,radius=6).solve(1.e-8)
        discrepancy = abs(check["coverage"]/values[-1]["coverage"]-1)
        slope = np.log10(values[-2]["coverage"]/values[-1]["coverage"])
        row = dict(C=C, floor=float(1-1/model.theta), constant=float(model.constant),
                   slope=float(slope), refined_difference=discrepancy, values=values)
        print(C, "slope", slope, "ratio",values[-1]["ratio"], "refine",discrepancy)
        out.append(row)
    return out


if __name__ == "__main__":
    start = perf_counter()
    path = Path(__file__).with_name("results") / "critical_audit.json"
    path.parent.mkdir(exist_ok=True)
    path.write_text(json.dumps(run(),indent=2,allow_nan=False),encoding="utf-8")
    print(f"{perf_counter()-start:.2f}s")
