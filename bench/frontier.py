"""A simultaneous audit of monotone stereo selection rules on a finite pool."""
from audit import *
import time
# Family failure budget .05 shared over 2 datasets, 6 fixed scores, 4 fractions
# for each replicate. No union over thresholds, LP solutions or risk settings.
DELTA=.05/(2*6*4)
FRACTIONS=(.10,.20,.35,.50)


def envelope(a,p,delta=DELTA,pointwise=False):
    """Audit count a to lower and upper remaining counts at every prefix."""
    t=2*LAMBDA[:,None]
    def expr(t):
        psi=np.log1p(p*np.expm1(t))
        logcost=log(2*len(t)*16/delta)
        if pointwise:logcost+=log(len(GRID))
        return (t*np.ravel(a)[None,:]-logcost)/psi-np.ravel(a)[None,:]
    return np.maximum(0,expr(t).max(axis=0)).reshape(a.shape),expr(-t).min(axis=0).reshape(a.shape)


def counts(y,z,q):
    a=np.zeros((4,3,len(GRID)))
    for i in range(4):
        for j in range(3):
            h=np.bincount(np.searchsorted(GRID,q[(y==i)&(z==j)],side='right')-1,minlength=len(GRID))
            a[i,j]=np.cumsum(h[::-1])[::-1]
    return a,np.bincount(y,minlength=4)


def intervals(a,n,p,version):
    if version=='raw':return a,a,n,n
    lo,hi=envelope(a,p,pointwise=version=='union')
    nl,nh=envelope(n,p,pointwise=version=='union')
    lo[:,:,-1]=hi[:,:,-1]=0.
    return lo,hi,nl,nh


def opt(box,shared,alpha,beta,outer=False,min_hits=None):
    lo,hi,nl,nh=box
    if outer:
        lo,hi,nl,nh=hi,lo,nh,nl
        if min(nh)<=0: return None,1.
    # True-state decision probability is a ratio of two finite counts.
    def flat(a):
        return a.sum(axis=1) if shared else a.reshape(len(a),-1)
    cov=flat(lo[:3])/nh[:3,None]
    W=(1-alpha)*hi[:3].copy()
    for i in range(3):W[i,i]=-alpha*lo[i,i]
    risk=flat(W)/nh[:3,None]
    H=flat(hi[3:])/nh[3]
    A=np.c_[np.vstack((-cov,risk,H)),np.r_[np.ones(3),np.zeros(4)]]
    b=np.r_[np.zeros(6),beta*nl[3]/nh[3]]
    if min_hits is not None:
        assert not outer
        A=np.vstack([A,np.r_[-flat(lo[:3]).sum(axis=0)/nh[:3].sum(),0.]])
        b=np.r_[b,-min_hits/nh[:3].sum()]
    g=1 if shared else 3
    E=np.c_[np.kron(np.eye(g),np.ones((1,len(GRID)))),np.zeros(g)]
    r=linprog(np.r_[np.zeros(cov.shape[1]),-1.],A_ub=A,b_ub=b,A_eq=E,b_eq=np.ones(g),
              bounds=(0,1),method='highs',options={'primal_feasibility_tolerance':1e-9})
    if not r.success:raise RuntimeError(r.message)
    assert np.max(A@r.x-b)<1e-7
    return r.x[:-1].reshape(g,-1),max(0.,-float(r.fun))


def evaluate_policy(a,n,p,t,N,shared,alpha,beta,version):
    box=intervals(a,n,p,version)
    w,lower=opt(box,shared,alpha,beta)
    upper=opt(box,shared,alpha,beta,outer=True)[1] if version=='prefix' else None
    # Expected table on remaining queries under random threshold draws.
    T=(t*w[None,:,:]).sum(axis=2)
    r=summarize(T,N)
    r.update(lower=lower if version!='raw' else None,upper=upper,
        support=int((w>1e-7).sum()),violated=bool((r['risk'] or 0)>alpha+1e-7 or r['null']>beta+1e-7))
    if upper is not None: assert upper+1e-7>=lower
    if upper is not None:
        r['oracle']=opt((t,t,N,N),shared,alpha,beta)[1]
        r['outer_failure']=bool(r['oracle']>upper+1e-7)
        r['lower_failure']=bool(r['mincov']+1e-7<lower)
    return r


def run(repeats=20):
    scenes,X,Y,S,idx,_=arrays()
    dataset=np.array([s['ds'] for s in scenes])[idx]
    rows=[]
    for ds in ('M','E'):
        y=Y[dataset==ds]
        methods=scores(S[dataset==ds],np.load(cache/('to'+ds+'.npy')))
        strong=np.load(cache/('strong'+ds+'.npy'))[:,:3]
        methods['SG+Learned']=(strong.argmax(axis=1),strong.max(axis=1))
        deep=np.load(cache/('deep'+ds+'.npy'))[:,:3]
        methods['HIT+Learned']=(deep.argmax(axis=1),deep.max(axis=1))
        dist=np.load(cache/'deep.npy')[dataset==ds,1:4]
        methods['HIT offset']=(dist.argmin(axis=1),1/(1+dist.min(axis=1)))
        for j in range(repeats):
            rand=np.random.default_rng(41100+j).random(len(y))
            for name,(z,q) in methods.items():
                total,N=counts(y,z,q)
                for p in FRACTIONS:
                    if name!='SG+Learned' and p!=.50:continue
                    cal=rand<p
                    a,n=counts(y[cal],z[cal],q[cal])
                    for alpha,beta in [(.10,.10)]+([(.05,.05),(.15,.15),(.2,.2),(.05,.20),(.10,1.)]
                                                     if name=='SG+Learned' and p==.50 else []):
                        modes=[(False,'prefix')]
                        if name in ('SG+Learned','Learned','HIT+Learned'):modes.append((True,'prefix'))
                        if name in ('SG+Learned','HIT+Learned'):modes.extend([(False,'raw'),(False,'union')])
                        for shared,version in modes:
                            r=evaluate_policy(a,n,p,total-a,N-n,shared,alpha,beta,version)
                            rows.append(dict(target=ds,scorer=name,seed=j,audit=p,alpha=alpha,beta=beta,
                                             shared=shared,version=version,**r))
            if j%5==0:print(ds,j,flush=True)
    (out/'frontier.json').write_text(json.dumps(rows,indent=1,allow_nan=False))
    return rows


def average(rows):
    keys='target scorer audit alpha beta shared version'.split()
    ids=sorted(set(tuple(r[k] for k in keys) for r in rows))
    report=[]
    for key in ids:
        sub=[r for r in rows if tuple(r[k] for k in keys)==key]
        row=dict(zip(keys,key))
        for field in ('lower','upper','mincov','avg','risk','null','totalerr','support','oracle'):
            vals=[r[field] for r in sub if r.get(field) is not None]
            row[field]=float(np.mean(vals)) if vals else None
        row['bound_failures']=sum(r.get('outer_failure',False) or r.get('lower_failure',False) for r in sub)
        row['defer_all']=sum(r['mincov']<=1e-8 for r in sub)
        row['fail']=sum(r['violated'] for r in sub)
        row['sd']=float(np.std([r['mincov'] for r in sub],ddof=1))
        report.append(row)
    return report


if __name__=='__main__':
    start=time.time()
    report=average(run())
    (out/'frontier_mean.json').write_text(json.dumps(report,indent=1,allow_nan=False))
    for r in report:
        if r['alpha']==r['beta']==.10 and (r['audit']==.5 or r['version']=='prefix'):
            print(*[r[k] for k in ('target','scorer','audit','shared','version')],
                  *[round(r[k]*100,2) if r[k] is not None else '-' for k in
                    ('lower','upper','mincov','avg','risk','null','totalerr','sd')],r['fail'],r['defer_all'])
    print(time.time()-start)
