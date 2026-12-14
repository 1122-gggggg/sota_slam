"""Grouped out-of-fold predictions, threshold policies, independent policy tests."""
import os
for key in ("OMP_NUM_THREADS","OPENBLAS_NUM_THREADS","MKL_NUM_THREADS"):
    os.environ[key]="1"
from pathlib import Path
import numpy as np
import json
from scipy.optimize import linprog
from sklearn.ensemble import HistGradientBoostingClassifier

root=Path(__file__).resolve().parent
cache=root/'cache'
out=root/'results'


def arrays():
    scenes=json.loads((cache/'scenes.json').read_text())
    x,y,s,index,coords=[],[],[],[],[]
    for i,r in enumerate(scenes):
        d=np.load(cache/(r['name']+'.npz'))
        x.append(d['X']); y.append(d['label']);s.append(d['s'])
        index.append(np.full(len(y[-1]),i))
        coords.append(np.column_stack((d['x'],d['y'])))
    return scenes,*[np.concatenate(v) for v in (x,y,s,index,coords)]


def assign(scenes,idx):
    folds=[]
    for d in ('E','M'):
        groups=sorted({r['group'] for r in scenes if r['ds']==d})
        for j,g in enumerate(groups):
            folds.append((g,j%4))
    return np.array([dict(folds)[r['group']] for r in scenes])[idx]


def fit(X,y,fold):
    for i in range(4):
        mask=(fold==i)|(fold==(i+1)%4)
        model=HistGradientBoostingClassifier(max_iter=80,max_leaf_nodes=15,
             early_stopping=False,learning_rate=.1,l2_regularization=1.,random_state=77)
        model.fit(X[~mask],y[~mask])
        p=np.zeros((len(X),4))
        p[mask]=model.predict_proba(X[mask])
        np.save(cache/f'fold{i}.npy',p)
        print('trained',i, np.sum(~mask), flush=True)


def scores(s,p):
    win=s.argmax(axis=1)
    sn=np.sort(s,axis=1)
    best=p[:,:3].argmax(axis=1)
    return {'NCC gap':(win,(sn[:,2]-sn[:,1])/2),
            'NCC peak':(win,(sn[:,2]+1)/2),
            'Learned':(best,p[:,:3].max(axis=1))}


def policy(q,z,y,alpha,beta,kind,steps=200):
    """Weight all threshold rules. Per-prediction and shared mixtures are nested."""
    shared=kind!='state'
    # Quantile thresholds calculated once on calibration observations.
    cuts=np.r_[np.unique(np.quantile(q,np.linspace(0,1,steps+1))),np.inf]
    m=len(cuts)
    P=np.zeros((4,3,m))
    for k in range(4):
        n=(y==k).sum()
        if not n: raise ValueError("Empty calibration stratum")
        for j in range(3):
            v=np.sort(q[(y==k)&(z==j)])
            P[k,j]=(len(v)-np.searchsorted(v,cuts))/n
    T=P.sum(axis=1) if shared else P.reshape(4,-1)
    width=T.shape[1]
    D=np.zeros((3,width))
    for j in range(3):
        D[j,0 if shared else j*m:m if shared else (j+1)*m]=P[j,j]
    A=np.c_[-T[:3],np.ones(3)]
    B=np.c_[(1-alpha)*T[:3]-D,np.zeros(3)]
    if kind=='pooled':
        B=np.bincount(y,minlength=4)[:3][None,:]@B/len(y)
    N=np.r_[T[3],0][None,:]
    groups=1 if shared else 3
    eq=np.c_[np.kron(np.eye(groups),np.ones((1,m))),np.zeros(groups)]
    result=linprog(np.r_[np.zeros(width),-1.],A_ub=np.vstack([A,B,N]),
        b_ub=np.r_[np.zeros(3+len(B)),beta], A_eq=eq,b_eq=np.ones(groups),method='highs')
    if not result.success: raise RuntimeError(result.message)
    return cuts, np.cumsum(result.x[:-1].reshape(groups,m),axis=1),float(-result.fun)


def apply(rule,q,z):
    cuts,weights,_=rule
    ix=np.searchsorted(cuts,q,side='right')-1
    return np.where(ix<0,0,np.clip(weights[z if len(weights)>1 else 0,ix],0.,1.))


def matrix(y,z,a):
    return np.bincount(4*y+z,weights=a,minlength=16).reshape(4,4)[:,:3]


def summarize(T,n):
    c=T.sum(axis=1)
    r=1-np.diag(T[:3])/np.maximum(c[:3],1e-15)
    r[c[:3]<1e-10]=np.nan
    return dict(mincov=float(np.min(c[:3]/n[:3])),avg=float(c[:3].sum()/sum(n[:3])),
        risk=float(np.max(r)) if np.isfinite(r).all() else None,null=float(c[3]/n[3]),
        totalerr=float(1-np.trace(T[:3])/c.sum()) if c.sum()>1e-10 else None,
        coverage=(c/n).tolist(),perrisk=[float(v) if np.isfinite(v) else None for v in r])


def evaluate(train=True):
    out.mkdir(exist_ok=True)
    scenes,X,y,s,idx,coords=arrays()
    ds=np.array([r['ds'] for r in scenes])[idx]
    fold=assign(scenes,idx)
    if train: fit(X,y,fold)
    records=[]
    for i in range(4):
        p=np.load(cache/f'fold{i}.npy')
        for d in ('M','E'):
            held=(ds==d)&(fold==i)
            # Full held scenes vs previous unseen calibration scenes, and a
            # diagnostic in which separate spatial blocks in the same scenes are labeled.
            tile=((coords[:,0]//60+coords[:,1]//60)%2)==0
            for setup,cal,test in [('transfer',(ds==d)&(fold==(i+1)%4),held),
                                   ('blocks',held&tile,held&~tile)]:
                methods=scores(s,p)
                for alpha,beta in [(.05,.05),(.10,.10),(.15,.15),(.20,.20)]:
                    for method,mode in [('NCC gap','shared'),('NCC peak','shared'),
                                         ('Learned','pooled'),('Learned','shared'),('Learned','state')]:
                        z,q=methods[method]
                        rule=policy(q[cal],z[cal],y[cal],alpha,beta,mode)
                        hz=z[test];hy=y[test];a=apply(rule,q[test],hz)
                        rec=dict(fold=i,ds=d,protocol=setup,method=method+' '+mode,alpha=alpha,
                                 calibration=rule[2],T=matrix(hy,hz,a).tolist(),n=np.bincount(hy,minlength=4).tolist())
                        rec['groups']={}
                        for g in np.unique(idx[test]):
                            flag=idx[test]==g
                            rec['groups'][scenes[g]['name']]=dict(T=matrix(hy[flag],hz[flag],a[flag]).tolist(),
                                        n=np.bincount(hy[flag],minlength=4).tolist())
                        records.append(rec)
    (out/'folds.json').write_text(json.dumps(records,indent=1,allow_nan=False))
    summary=aggregate(records)
    (out/'summary.json').write_text(json.dumps(summary,indent=1,allow_nan=False))
    return summary


def aggregate(records):
    names=('ds','protocol','alpha','method')
    keys=sorted({tuple(r[k] for k in names) for r in records})
    rows=[]
    for key in keys:
        sub=[r for r in records if tuple(r[k] for k in names)==key]
        T=np.sum([r['T'] for r in sub],axis=0)
        n=np.sum([r['n'] for r in sub],axis=0)
        rows.append({**dict(zip(names,key)),**summarize(T,n),'n':n.tolist(),
                     'cal':float(np.mean([r['calibration'] for r in sub]))})
    return rows


if __name__=='__main__':
    import sys
    for r in evaluate('--cached' not in sys.argv):
        if r['alpha']==.1:
            print(r['ds'],r['protocol'],r['method'],*[None if r[k] is None else round(r[k],4)
                     for k in ('mincov','avg','risk','null','totalerr','cal')])
