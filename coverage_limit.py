"""Full-vector feasibility and small-coverage bounds for equal local variances."""
from math import ceil, exp, log, pi, sqrt, lgamma
from decimal import Decimal, localcontext
from pathlib import Path
import json


def theta_interval(m, sigma, tau, period=4):
    """Independent high-precision ratio check using a folded 128-node sum.

    For the documented parameter range only. The denominator is the unwrapped
    all-zero candidate sampled on the infinite line. Both sums are folded.
    """
    if not (1 <= m <= 100 and .6 <= sigma <= 1 and .5 <= tau <= 1.5 and period == 4):
        raise ValueError("Outside the range tested by this high-precision check")
    with localcontext() as ctx:
        ctx.prec = 50
        s, t = Decimal(str(sigma))/period, Decimal(str(tau))/period
        precision = 1/t**2 + m/s**2
        n = 128
        copies = 4
        def terms(x, p):
            return sum((-(x+j)**2*p/2).exp() for j in range(-copies, copies+1))
        numerator = denominator = Decimal(0)
        for i in range(n//2+1):
            x = Decimal(i)/n
            factor = 1 if i in (0, n//2) else 2
            numerator += factor*terms(x, 1/t**2)*terms(x, 1/s**2)**m
            denominator += factor*terms(x, precision)
        # pi > 3.14. Relative grid error for each component and relative
        # omitted wrap tail for both numerator and denominator.
        h = (-2*Decimal("3.14")**2*n**2/precision).exp()
        a = 2*h/(1-h)
        p = min(1/s**2,1/t**2)
        b = 2*(m+1)*(-copies*(copies+1)*p/2).exp()/(1-(-(copies+1)*p).exp())
        ratio = numerator/denominator
        safety = Decimal('1e-35')
        return (float(ratio*(1-a)*(1-b)/(1+a)-safety) - 1e-13,
                float(ratio*(1+a)/((1-a)*(1-b))+safety) + 1e-13)


def cover_cap(m, u, v, alpha, theta_lower):
    """Use only coordinate and shared directions in the curvature matrix."""
    slack = 1/(1-alpha) - theta_lower
    if slack <= 0:
        return 0.
    a = exp(-.5*(1-v/(u+m*v))/u)
    h = exp(-.5*m/(u+m*v)) if m > 1 else 0.
    logdet = (m-1)*log(a/u**2) + log((a+m*h)/(u+m*v)**2)
    log_peak = -.5*(m*log(2*pi)+(m-1)*log(u)+log(u+m*v))
    log_volume = .5*m*log(pi*slack*(m+2)/m) - lgamma(m/2+1) - .5*logdet
    return min(1., exp(log_peak+log_volume-log(1-alpha)))


def sweep(sigma=.85, tau=1.2, alpha=.01):
    u, v = (sigma/4)**2, (tau/4)**2
    # For m>=2, distinct coordinate and shared shifts imply
    # theta >= 1 + 2*m*exp(-1/(2u)) + 2*exp(-1/(2v)).
    cutoff = max(2, ceil((1/(1-alpha)-1-2*exp(-.5/v))/(2*exp(-.5/u))))
    if cutoff > 101:
        raise ValueError("Tail cut too large for the high-precision verification")
    rows = []
    for m in range(1,cutoff):
        low, high = theta_interval(m, sigma, tau)
        if low <= 1/(1-alpha) <= high:
            raise ArithmeticError("Unable to separate floor from target")
        rows.append(dict(m=m, risk_min=1-2/(low+high), feasible=high < 1/(1-alpha),
                         cap=cover_cap(m,u,v,alpha,low),
                         theta_low=low, theta_high=high))
    return dict(sigma=sigma, tau=tau, alpha=alpha, period=4, excluded_from=cutoff, rows=rows)


if __name__ == "__main__":
    data = sweep()
    rows = data["rows"]
    print("Positive coverage possible at m =", [r["m"] for r in rows if r["feasible"]])
    print("Risk floor minimum", min(rows,key=lambda x:x["risk_min"]))
    print("Largest upper bound", max(rows,key=lambda x:x["cap"]))
    print("Infinite tail excluded from", data["excluded_from"])
    out = Path(__file__).with_name("results")
    out.mkdir(exist_ok=True)
    (out/"coverage_limit.json").write_text(json.dumps(data,indent=2),encoding="utf-8")
