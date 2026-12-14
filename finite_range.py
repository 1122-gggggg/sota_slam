"""Finite Gaussian lattice audit in one dimension, using log probabilities.

Y = k + N(0, sd**2), |k| <= L. Each k has its own conditional risk
constraint. The mechanism below uses deterministic, very small intervals.
NumPy and the standard library only. No simulated rare events.
"""
from math import ceil, erfc, exp, fsum, log, pi, sqrt
import json
from pathlib import Path
import numpy as np


def theta_excess(sd, scale, h):
    return 2*fsum(exp(-.5*scale*(i/sd)**2) for i in range(1,h+1))


def critical_scale(sd, alpha):
    """Bisection on excess lattice mass. Bracket truncation via geometric tails."""
    if not (0 < alpha < 1 and 0 < sd <= 10):
        raise ValueError("Invalid risk or SD")
    target = alpha/(1-alpha)
    h = ceil(12*sd)+1
    def mass(a, upper):
        x = theta_excess(sd,a,h)
        tail = 2*exp(-.5*a*((h+1)/sd)**2)/(-np.expm1(-a*(2*h+3)/(2*sd**2)))
        return x + (tail if upper else 0.)
    if mass(1., False) <= target:
        raise ValueError("Requires alpha below infinite-lattice floor")
    def solve(upper):
        left, right = 1., 2.
        while mass(right,upper) > target:
            right *= 2
        for _ in range(60):
            mid = .5*(left+right)
            if mass(mid,upper) > target:
                left = mid
            else:
                right = mid
        return right if upper else left
    return solve(False),solve(True)


def log_normal_tail(x):
    """log P(N(0,1) >= x), with a Mills upper bound for very large x."""
    if x < 30:
        return log(.5*erfc(x/sqrt(2)))
    return -.5*x*x-log(x)-.5*log(2*pi)


def gate_design(L, sd, alpha, scale):
    """Return (center, log half width), avoiding underflow for tiny gates."""
    x = np.arange(-L,L+1,dtype=float)
    # Upper bound on sum of all relative wrong masses before integrating.
    h = ceil(12*sd)+1
    excess = theta_excess(sd,scale,h)
    excess += 2*exp(-.5*scale*((h+1)/sd)**2)/(-np.expm1(-scale*(2*h+3)/(2*sd**2)))
    margin = log(alpha/(1-alpha)/excess)
    if margin <= 0:
        raise ValueError("Need positive design margin")
    r = min(.25*scale, sd, .25*margin*sd**2/((scale+1)*L+sd))
    centers = scale*x
    log_width = log(r) + scale*(scale-1)*(x*x-L*L)/(2*sd**2)
    return centers, log_width


def audit_gates(L, sd, alpha, scale, nodes=16):
    """Integrate each disjoint interval directly under each true state."""
    centers, log_width = gate_design(L,sd,alpha,scale)
    return integrate_intervals(L,sd,centers,log_width,nodes)


def integrate_intervals(L,sd,centers,log_width,nodes):
    x = np.arange(-L,L+1,dtype=float)
    gaps = np.diff(centers)
    width = np.exp(log_width)
    if not np.all(gaps > width[:-1]+width[1:]):
        raise ValueError("Overlapping decisions")
    d = centers[None,:] - x[:,None]
    # Factor out the central density and keep the half-width in log form.
    z,w = np.polynomial.legendre.leggauss(nodes)
    correction = np.zeros_like(d)
    for t, a in zip(z,w):
        dx = width*t
        correction += a*np.exp(-(d*dx+.5*dx**2)/sd**2)
    matrix = log_width - .5*(d/sd)**2 - log(sd*sqrt(2*pi)) + np.log(correction)
    log_cover = np.logaddexp.reduce(matrix,axis=1)
    risk = -np.expm1(np.diag(matrix)-log_cover)
    return dict(log_min_coverage=float(log_cover.min()), max_risk=float(risk.max()),
                log_center_coverage=float(log_cover[L]), center_risk=float(risk[L]),
                edge_risk=float(risk[-1]))


def sandwich(L, sd, alpha):
    """Log lower and upper bounds for the optimal worst-state coverage."""
    if not isinstance(L,int) or L < 1:
        raise ValueError("Positive integer L required")
    low,high = critical_scale(sd,alpha)
    offset = min(1/L**2,(low-1)/2)
    plus,minus = high+offset,low-offset
    _,log_width = gate_design(L,sd,alpha,plus)
    # Each cell integral exceeds width times the worst density in its gate.
    radius = exp(log_width[-1])
    cost = ((plus-1)*L*radius+.5*radius**2)/sd**2
    lower = float(log_width[L]+log(2/(sd*sqrt(2*pi)))-cost)
    h = 1
    while theta_excess(sd,minus,h) <= alpha/(1-alpha):
        h += 1
    margin = theta_excess(sd,minus,h) - alpha/(1-alpha)
    # In the weighted dual, positive payoff requires an exterior observation.
    if h > L:
        upper = 0.
    else:
        t = sqrt(minus*(minus-1))*max(0.,L-h-.5)/sd
        upper = min(0.,log(2/((1-alpha)**2*margin))+.5*log(minus/(minus-1))+log_normal_tail(t))
    return dict(L=L, scale_low=minus, scale_high=plus, h=h, log_lower=lower, log_upper=upper,
                rate_lower=-upper/L**2, rate_upper=-lower/L**2)


def critical_check(L, sd):
    """Explicit one-dimensional critical-rate bounds (states -L,...,+L)."""
    R = L/sd
    theta = 1. + theta_excess(sd,1.,ceil(12*sd)+1)
    # Constructive bound: intervals in whitened coordinates, shift 1+R^-2.
    a = 1 + R**-2
    c = .1*min(1.,1/sd)
    half_radius = c/R
    lower = (2*half_radius/sqrt(2*pi) *
             exp(-a/2-.5*((1+c)/R)**2))
    # Dual envelope using all symmetric offsets through 12 SD (a subset
    # always gives an upper bound). The closest pair supplies curvature.
    eta = R**-2
    weighted, total = 0.,0.
    def weight(i):
        return (1-(i/(L+1))**2)**3
    for i in range(L+1):
        w = weight(i)
        gain = theta+eta-1
        curvature = 0.
        for j in range(1,min(L-i,ceil(12*sd)+1)+1):
            r = exp(-.5*(j/sd)**2)*sqrt(weight(i+j)*weight(i-j))/w
            gain -= 2*r
            if j == 1:
                curvature = r/sd**2
        gain = max(gain,0.)
        value = gain
        if curvature:
            value = min(gain,4*gain**1.5/(3*sqrt(2*pi*curvature)))
        mult = 1 if i==0 else 2
        weighted += w*mult*value
        total += w*mult
    upper = min(1.,theta*weighted/(eta*total))
    row = dict(L=L,lower=lower,upper=upper,scaled_lower=L*lower,scaled_upper=L*upper)
    if L<=64:
        # Direct integral independent of the inequality used in the proof.
        center = a*np.arange(-L,L+1,dtype=float)
        half = sd*half_radius*np.exp(.5*a*((np.arange(-L,L+1)/L)**2-1))
        integral = integrate_intervals(L,sd,center,np.log(half),16)
        row.update(coverage=exp(integral["log_min_coverage"]),
                   max_risk=integral["max_risk"],target=1.-1./theta)
    return row


def check(sd=.34, alpha=.01):
    scale = critical_scale(sd,alpha)[1]
    rate = scale*(scale-1)/(2*sd**2)
    rows = []
    for L in (1,2,4,8,16,32,64,128,256,512,1024):
        row = sandwich(L,sd,alpha)
        if L <= 64:
            row["gates"] = audit_gates(L,sd,alpha,row["scale_high"])
        rows.append(row)
    return dict(sd=sd,alpha=alpha,infinite_floor=1-1/(1+theta_excess(sd,1,20)),
                critical=scale,limit_rate=rate,rows=rows,
                at_floor=[critical_check(r["L"],sd) for r in rows])


if __name__ == "__main__":
    data = check()
    print("Infinite floor, critical scale, rate",data['infinite_floor'],data['critical'],data['limit_rate'])
    for r in data['rows']:
        print(r["L"],r["rate_lower"],r["rate_upper"],r.get("gates",""))
    folder = Path(__file__).with_name("results")
    folder.mkdir(exist_ok=True)
    (folder/"finite_range.json").write_text(json.dumps(data,indent=2,allow_nan=False),encoding="utf-8")
