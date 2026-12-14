"""Primal/dual certificate for states -1, 0, 1 with independent risk constraints."""
from math import erf, erfc, exp, sqrt
from statistics import NormalDist
from pathlib import Path
import json


def certify(sd=.34, alpha=.01):
    rho = alpha/(1-alpha)

    def tail(x):
        return .5*erfc(x/(sd*sqrt(2)))

    def masses(a,t):
        # True label is zero or +1. The negative side follows by reflection.
        f0 = erf(a/(sd*sqrt(2)))
        e0 = 2*tail(t)
        f1 = tail(t-1)
        e1 = tail(1-a)-tail(1+a)+tail(t+1)
        return f0,e0,f1,e1

    def boundary(a):
        t = -sd*NormalDist().inv_cdf(.5*rho*erf(a/(sd*sqrt(2))))
        _,_,f1,e1 = masses(a,t)
        return t,e1-rho*f1

    lo,hi = .01,.25
    if not boundary(lo)[1]<0<boundary(hi)[1]:
        raise ValueError("No verified bracket for this parameter pair")
    for _ in range(54):
        a = .5*(lo+hi)
        if boundary(a)[1]>0:
            hi=a
        else:
            lo=a
    a = lo
    t = boundary(a)[0]
    # Dual maximizes coverage at state zero. At its optimum the other
    # states must have at least as much coverage for the bound to be tight.
    A = lambda y: exp((y-.5)/sd**2)
    H = A(a)+A(-a)
    G = rho*A(t)-A(-t)
    v = (1+rho)/(H-rho*G)
    u = 1 + v*G
    if not (0<a<t and v>0 and u>1):
        raise ArithmeticError("Wrong dual sign or ordering")
    f0,e0,f1,e1 = masses(a,t)
    # The two dual score roots are a,t. Their signs follow by monotonicity.
    dual = f0+e0+u*(rho*f0-e0)+2*v*(rho*f1-e1)
    # Use an interior feasible point, avoiding equality at rounding precision.
    safe_a = a-1e-10
    safe_t = boundary(safe_a)[0]+1e-12
    f0,e0,f1,e1 = masses(safe_a,safe_t)
    lower = min(f0+e0,f1+e1)
    if not (e0 < rho*f0 and e1 < rho*f1 and 0 <= dual-lower < 1e-8):
        raise ArithmeticError("Primal/dual check failed")
    return dict(sd=sd,alpha=alpha,center_cutoff=a,tail_cutoff=t,u=u,v=v,
                feasible_center=safe_a,feasible_tail=safe_t,
                center_coverage=f0+e0,outer_coverage=f1+e1,
                center_risk=e0/(f0+e0),outer_risk=e1/(f1+e1),
                lower=lower,upper=dual,gap=dual-lower)


if __name__ == "__main__":
    data = certify()
    print(data)
    path = Path(__file__).with_name("results") / "three_state.json"
    path.parent.mkdir(exist_ok=True)
    path.write_text(json.dumps(data,indent=2,allow_nan=False),encoding="utf-8")
