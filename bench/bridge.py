"""Exact Gaussian threshold tables and coin-audited synthetic pools."""
from frontier import *
from scipy.special import ndtr

def table(s=.34):
    t=GRID
    m=np.arange(-1,2)[:,None]
    left=ndtr((-.5-t-m)/s)
    right=ndtr((m-.5-t)/s)
    half=np.maximum(0.,.5-t)
    center=ndtr((half-m)/s)-ndtr((-half-m)/s)
    return np.stack([left,center,right],axis=1)

def solve3(box,shared):
    # Inert fourth row, with no predictions and positive denominator for scaling.
    # Its inequality is identically 0 <= 0. No simulated misses.
    lo,hi,nl,nh=box
    pad=lambda x:np.pad(x,((0,1),(0,0),(0,0)))
    return opt((pad(lo),pad(hi),np.r_[nl,1.],np.r_[nh,1.]),shared,.01,0.)

def main():
    P=table()
    group=np.ones(3)
    report={'shared':solve3((P,P,group,group),True)[1],'separate':solve3((P,P,group,group),False)[1],'runs':[]}
    print(report,flush=True)
    # Draw the number of observations in each (slot, score bin) exactly,
    # then draw the number of audited observations within each bin.
    pmf=np.maximum(0.,P[:,:,:-1]-P[:,:,1:])
    for n in [10000,100000,1000000]:
        for seed in range(20):
            rng=np.random.default_rng(101000+seed)
            z=np.array([rng.multinomial(n,r.ravel()/r.sum()).reshape(r.shape) for r in pmf])
            h=rng.binomial(z,.5)
            def counts(x):
                return np.pad(np.cumsum(x[:,:,::-1],axis=2)[:,:,::-1],((0,0),(0,0),(0,1)))
            A=counts(h)
            C=counts(z-h)
            N=C[:,:,0].sum(axis=1)
            L,U=envelope(A,.5,.05)
            L[:,:,-1]=U[:,:,-1]=0
            nl,nh=envelope(n-N,.5,.05)
            w,v=solve3((L,U,nl,nh),False)
            T=(C*w[None,:,:]).sum(axis=2)
            c=T.sum(axis=1)
            risk=float(max(1.-T.diagonal()/c)) if min(c)>0 else None
            report['runs'].append(dict(n=n,seed=seed,lower=v,measured=float(min(c/N)),risk=risk))
        a=report['runs'][-20:]
        print(n, np.mean([[r['lower'],r['measured']] for r in a],0),sum(r['risk'] is None for r in a),max(r['risk'] or 0 for r in a))
    out.mkdir(exist_ok=True)
    (out/'bridge.json').write_text(json.dumps(report,indent=1,allow_nan=False))
if __name__=='__main__':main()
