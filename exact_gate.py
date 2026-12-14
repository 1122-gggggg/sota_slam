"""Rational enclosures for the scalar three-site decision problem."""
from fractions import Fraction as F
from math import factorial, isqrt
from pathlib import Path
import json

class Interval:
    def __init__(self,lo,hi=None):
        self.lo=F(lo)
        self.hi=self.lo if hi is None else F(hi)
        assert self.lo<=self.hi
    def __add__(self,b):
        b=box(b)
        return Interval(self.lo+b.lo,self.hi+b.hi)
    __radd__=__add__
    def __neg__(self):return Interval(-self.hi,-self.lo)
    def __sub__(self,b):return self+(-box(b))
    def __rsub__(self,b):return box(b)+(-self)
    def __mul__(self,b):
        b=box(b)
        q=[x*y for x in (self.lo,self.hi) for y in (b.lo,b.hi)]
        return Interval(min(q),max(q))
    __rmul__=__mul__
    def __rtruediv__(self,b):
        assert self.lo*self.hi>0
        return box(b)*Interval(1/self.hi,1/self.lo)
    def __truediv__(self,b):return self*(1/box(b))
    def rounded(self):
        # Limit denominator growth with explicit outward rounding.
        return Interval(self.lo*S//1/S,-((-self.hi)*S//1)/S)
def box(x):return x if isinstance(x,Interval) else Interval(x)
S=F(10**38)

def atan_recip(k):
    a=sum(F((-1)**j,(2*j+1)*k**(2*j+1)) for j in range(40))
    return Interval(a,a+F(1,81*k**81))

def sqrt_bounds(x):
    lo=isqrt(int(x.lo*S*S))
    hi=isqrt(int(x.hi*S*S))+1
    return Interval(lo/S,hi/S)

sigma=F(34,100)
xi=F(1,99)
pi=16*atan_recip(5)-4*atan_recip(239)
normalizer=sqrt_bounds(2*pi)
def series(x,integrate=False):
    # exp(-x) or integral_0^1 exp(-x*u^2)du for a nonnegative x.
    assert 0<=x<=18
    def term(n):return (-x)**n/(factorial(n)*(2*n+1 if integrate else 1))
    a=sum(term(j) for j in range(120))
    return Interval(a,a+term(120)).rounded()
def tail(x):
    z=x/sigma
    return F(1,2)-z*series(z*z/2,True)/normalizer
def likelihood(y):
    t=(y-F(1,2))/sigma**2
    return series(-t) if t<=0 else 1/series(t)
def masses(a,t):
    return 1-2*tail(a),2*tail(t),tail(t-1),tail(1-a)-tail(1+a)+tail(1+t)

def check():
    a,t=F('0.133440425285'),F('1.006149988236')
    g=xi*likelihood(t)-likelihood(-t)
    v=(1+xi)/(likelihood(a)+likelihood(-a)-xi*g)
    u=1+v*g
    assert u.lo>1 and v.lo>0 and 0<a<t
    f,e,F1,E1=masses(a,t)
    upper=f+e+u*(xi*f-e)+2*v*(xi*F1-E1)
    a0,t0=F('0.133440425185'),F('1.006149988312')
    f,e,F1,E1=masses(a0,t0)
    lower=f+e
    assert (xi*f-e).lo>0 and (xi*F1-E1).lo>0 and (F1+E1).lo>lower.hi
    assert F('0.30837412618')<lower.lo<=upper.hi<F('0.30837412642')
    return dict(lower='0.30837412618',upper='0.30837412642',
                feasible=[str(a0),str(t0)],dual_crossings=[str(a),str(t)])
if __name__=='__main__':
    r=check()
    print(r)
    folder=Path(__file__).with_name('results')
    folder.mkdir(exist_ok=True)
    (folder/'exact_gate.json').write_text(json.dumps(r,indent=2))
