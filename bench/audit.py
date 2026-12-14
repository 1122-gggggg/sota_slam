"""Design-based finite-pool calibration for a frozen scoring rule."""
from evaluate import *
from math import log
LAMBDA=2.**np.arange(-6,3)
GRID=np.r_[np.linspace(0.,1.,201),np.inf]


def bounds(count,delta=.05):
    # Draw an independent fair coin per query after freezing scores. Divide
    # the failure probability among 12 prefix streams and four group totals.
    lam=LAMBDA[:,None]
    psi=np.logaddexp(lam,-lam)-log(2.)
    margin=log(2*16*len(lam)/delta)
    a=np.asarray(count)
    u=a.ravel()[None,:]
    low=np.maximum(0,((lam-psi)*u-margin)/(lam+psi)).max(axis=0)
    high=(((lam+psi)*u+margin)/(lam-psi)).min(axis=0)
    return low.reshape(a.shape),high.reshape(a.shape)


def solve(q,z,y,alpha=.10,beta=.10,mode='separate',guard=True,delta=.05):
    # Only labels on the randomly selected calibration subset enter here.
    n=np.bincount(y,minlength=4).astype(float)
    if len(n)!=4 or min(n)==0: raise ValueError("Missing calibration state")
    m=len(GRID)
    A=np.zeros((4,3,m))
    for i in range(4):
        for j in range(3):
            sorted_q=np.sort(q[(y==i)&(z==j)])
            A[i,j]=len(sorted_q)-np.searchsorted(sorted_q,GRID)
    if guard:
        low,high=bounds(A,delta)
        nlow,nhigh=bounds(n,delta)
        low[:,:,-1]=high[:,:,-1]=0.  # deterministic abstention
    else:
        low=high=A
        nlow=nhigh=n
    risk=high[:3].copy()*(1-alpha)
    for i in range(3):
        risk[i,i]=-alpha*low[i,i]
    shared=mode=='shared'
    def flat(a):
        return a.sum(axis=1) if shared else a.reshape(len(a),-1)
    # Target T is the worst potential decision rate over the three real states.
    M=flat(low[:3])/nhigh[:3,None]
    W=flat(risk)/nhigh[:3,None]
    N=flat(high[3:])/nhigh[3]
    g=1 if shared else 3
    constraints=np.c_[np.vstack((-M,W,N)),np.r_[np.ones(3),np.zeros(4)]]
    eq=np.c_[np.kron(np.eye(g),np.ones((1,m))),np.zeros(g)]
    rhs=np.r_[np.zeros(6),beta*nlow[3]/nhigh[3]]
    res=linprog(np.r_[np.zeros(g*m),-1.],A_ub=constraints,b_ub=rhs,
         A_eq=eq,b_eq=np.ones(g),method='highs',options={'primal_feasibility_tolerance':1e-9})
    if not res.success: raise RuntimeError(res.message)
    if np.max(constraints@res.x-rhs)>1e-7:raise ArithmeticError("Infeasible mixture")
    return GRID,np.cumsum(res.x[:-1].reshape(g,m),axis=1),float(-res.fun)


def predict():
    scenes,X,y,s,idx,coords=arrays()
    ds=np.array([r['ds'] for r in scenes])[idx]
    for target in ['E','M']:
        test=ds==target
        h=HistGradientBoostingClassifier(max_iter=80,max_leaf_nodes=15,
                    early_stopping=False,learning_rate=.1,l2_regularization=1.,random_state=77)
        h.fit(X[~test],y[~test])
        np.save(cache/('to'+target+'.npy'),h.predict_proba(X[test]))
        print("trained for",target,flush=True)


def run(repetitions=20):
    scenes,X,labels,score,idx,coords=arrays()
    ds=np.array([r['ds'] for r in scenes])[idx]
    runs=[]
    for target in ('E','M'):
        y=labels[ds==target]
        p=np.load(cache/('to'+target+'.npy'))
        methods=scores(score[ds==target],p)
        for seed in range(repetitions):
            audit=np.random.default_rng(90310+seed).random(len(y))<.5
            test=~audit
            n=np.bincount(y[test],minlength=4)
            for alpha in (.05,.10,.15,.20):
                for method,mode,guard in [('NCC gap','separate',True),('NCC peak','separate',True),
                           ('Learned','shared',True),('Learned','separate',True),
                           ('Learned','separate',False)]:
                    z,q=methods[method]
                    rule=solve(q[audit],z[audit],y[audit],alpha,alpha,mode,guard)
                    a=apply(rule,q[test],z[test])
                    T=matrix(y[test],z[test],a)
                    metrics=summarize(T,n)
                    name=method+' '+mode+('' if guard else ' no guard')
                    rec=dict(ds=target,method=name,alpha=alpha,seed=seed,
                             cert=rule[2] if guard else None,**metrics)
                    rec['fail']=bool((metrics['risk'] or 0)>alpha+1e-8 or metrics['null']>alpha+1e-8
                                     or (guard and metrics['mincov']+1e-8<rule[2]))
                    runs.append(rec)
            if seed==0:print(target,'first replicate',flush=True)
    (out/'audit.json').write_text(json.dumps(runs,indent=1,allow_nan=False))
    for key in sorted({(r['ds'],r['alpha'],r['method']) for r in runs}):
        arr=[r for r in runs if (r['ds'],r['alpha'],r['method'])==key]
        vals=[]
        for k in ('cert','mincov','avg','risk','null','totalerr'):
            v=[r[k] for r in arr if r[k] is not None]
            vals.append(round(np.mean(v)*100,2) if v else None)
        print(*key,*vals,sum(r['fail'] for r in arr),flush=True)


if __name__=='__main__':
    import sys
    if '--cached' not in sys.argv:predict()
    run()
