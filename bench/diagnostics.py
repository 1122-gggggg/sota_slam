"""Coverage trade-off and within-pool spatial heterogeneity on the same audit event."""
from frontier import *

def run_diagnostics():
    scenes,_,Y,_,idx,_=arrays()
    dataset=np.array([s['ds'] for s in scenes])[idx]
    rows=[]
    for d in 'ME':
        y=Y[dataset==d]
        group=idx[dataset==d]
        s=np.load(cache/('strong'+d+'.npy'))[:,:3]
        z,q=s.argmax(1),s.max(1)
        for seed in range(20):
            take=np.random.default_rng(41100+seed).random(len(y))<.5
            a,n=counts(y[take],z[take],q[take])
            box=intervals(a,n,.5,'prefix')
            lo,hi,nl,nh=box
            shared=opt(box,True,.1,.1)
            hits=(lo[:3]*shared[0][None,:,:]).sum()
            diag=lo[np.arange(3),np.arange(3)]
            wrong=hi[:3].sum(1)-hi[np.arange(3),np.arange(3)]
            feasible=(.9*wrong<=.1*diag).all(axis=0)&(hi[3].sum(0)<=.1*nl[3])
            floor=(lo[:3].sum(axis=1)/nh[:3,None]).min(axis=0)
            k=np.argmax(np.where(feasible,floor,-1.))
            rules={'single':(np.eye(len(GRID))[[k]],floor[k]),'shared':shared,
                   'matched':opt(box,False,.1,.1,min_hits=hits),
                   'free':opt(box,False,.1,.1)}
            for name,(w,v) in rules.items():
                prob=apply((GRID,w.cumsum(1),v),q,z)
                rem=~take
                r=summarize(matrix(y[rem],z[rem],prob[rem]),np.bincount(y[rem],minlength=4))
                misses=rem&(y==3)
                rates={scenes[i]['name']:float(prob[misses&(group==i)].mean()) for i in np.unique(group[misses])}
                rows.append(dict(ds=d,seed=seed,rule=name,lower=float(v),
                     hits_lower=float((lo[:3]*w[None,:,:]).sum()/nh[:3].sum()),
                     by_pair=rates,**r))
            assert rows[-2]['hits_lower']>=rows[-3]['hits_lower']-1e-7
    out.mkdir(exist_ok=True)
    (out/'diagnostics.json').write_text(json.dumps(rows,indent=1,allow_nan=False))
    for d in 'ME':
        for name in rules:
            a=[r for r in rows if r['rule']==name and r['ds']==d]
            print(d,name,*[round(100*np.mean([r[key] for r in a]),3) for key in
                ['lower','hits_lower','mincov','avg','risk','null']])
            if name=='free':
                rates={k:np.mean([r['by_pair'][k] for r in a]) for k in a[0]['by_pair']}
                print(len(rates),sum(t>.1 for t in rates.values()),max(rates,key=rates.get),max(rates.values()))
if __name__=='__main__':run_diagnostics()
