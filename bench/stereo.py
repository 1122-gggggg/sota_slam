"""Candidate generation uses only rectified images and the disparity search range."""
from pathlib import Path
import numpy as np
import cv2
import zipfile, time, json, re
cv2.setNumThreads(1)
root=Path(__file__).resolve().parent
data=root/'data'


def pfm(blob):
    magic, dims, sign, raw = blob.split(b'\n',3)
    w,h = map(int,dims.split())
    assert magic.strip()==b'Pf'
    return np.frombuffer(raw,dtype='<f4' if float(sign)<0 else '>f4').reshape(h,w)[::-1].copy()


def images():
    with zipfile.ZipFile(data/'MiddEval3-data-Q.zip') as rgb, zipfile.ZipFile(data/'MiddEval3-GT0-Q.zip') as gt:
        for path in sorted(x for x in rgb.namelist() if 'trainingQ/' in x and x.endswith('calib.txt')):
            d=path.removesuffix('calib.txt')
            def read(z,f,mode=0):
                return cv2.imdecode(np.frombuffer(z.read(d+f),np.uint8),mode)
            D=int(re.search(r'ndisp=(\d+)',rgb.read(path).decode())[1])
            name=d.split('/')[-2]
            group={'MotorcycleE':'Motorcycle','PianoL':'Piano','PlaytableP':'Playtable'}.get(name,name)
            yield 'M',name,group,read(rgb,'im0.png'),read(rgb,'im1.png'),D,pfm(gt.read(d+'disp0GT.pfm')),read(gt,'mask0nocc.png')
    for d in sorted((data/'eth').glob('*')):
        if not (d/'disp0GT.pfm').exists():continue
        def read(f,mode=0):return cv2.imread(str(d/f),mode)
        yield 'E',d.name,d.name.rsplit('_',1)[0],read('im0.png'),read('im1.png'),96,pfm((d/'disp0GT.pfm').read_bytes()),read('mask0nocc.png')


def proposals(L,R,D):
    h,w=L.shape
    yy,xx=np.mgrid[9:h-9:6, max(28,D//2):w-9:6]
    y,x=yy.ravel(),xx.ravel()
    # Evaluate a single NCC volume. Right winners are updated online.
    l,r=L.astype(np.float32),R.astype(np.float32)
    def avg(a):return cv2.blur(a,(9,9))
    ml,mr=avg(l),avg(r)
    sl=np.sqrt(np.maximum(avg(l*l)-ml*ml,0))
    sr=np.sqrt(np.maximum(avg(r*r)-mr*mr,0))
    vol=np.full((len(y),D),-2.,np.float32)
    best=np.full_like(r,-2.)
    dr=np.zeros_like(R,dtype=np.int16)
    for d in range(D):
        n=w-d
        a=avg(l[:,d:]*r[:,:n])-ml[:,d:]*mr[:,:n]
        a/=np.maximum(sl[:,d:]*sr[:,:n],1.)
        np.clip(a,-1,1,out=a)
        ok=(x>=d+8)
        vol[ok,d]=a[y[ok],x[ok]-d]
        better=a>best[:,:n]
        dr[:,:n][better]=d
        np.maximum(best[:,:n],a,out=best[:,:n])
    work=vol.copy()
    ids=[]
    for _ in range(3):
        d=work.argmax(axis=1)
        ids.append(d)
        work[np.abs(np.arange(D)[None,:]-d[:,None])<4]=-2
    peaks=np.sort(np.stack(ids,axis=1),axis=1)
    score=vol[np.arange(len(y))[:,None],peaks]
    assert score.min()>-2
    winner=ids[0]
    median=cv2.medianBlur(winner.reshape(yy.shape).astype(np.float32),3).ravel()
    features=[sl[y,x],vol.max(axis=1),work.max(axis=1),np.sum(vol>vol.max(axis=1)[:,None]-.05,axis=1)]
    for j in range(3):
        d=peaks[:,j]
        xr=x-d
        left=vol[np.arange(len(y)),np.maximum(d-1,0)]
        right=vol[np.arange(len(y)),np.minimum(d+1,D-1)]
        features.extend([score[:,j],d/D,score[:,j]-np.maximum(left,right),np.abs(d-dr[y,xr]),
                         best[y,xr]-score[:,j],np.abs(d-median),sr[y,xr],np.abs(l[y,x]-r[y,xr])])
    return y,x,peaks,score,np.stack(features,axis=1)


def main():
    cache=root/'cache'
    cache.mkdir(exist_ok=True)
    start=time.perf_counter()
    report=[]
    for ds,name,group,L,R,D,gt,valid in images():
        y,x,p,s,X=proposals(L,R,D)
        good=(valid[y,x]==255)&np.isfinite(gt[y,x])
        y,x,p,s,X=(a[good] for a in (y,x,p,s,X))
        dist=np.abs(p-gt[y,x,None])
        label=np.where(dist.min(axis=1)<=1,dist.argmin(axis=1),3)
        assert np.isfinite(X).all()
        rec=dict(ds=ds,name=name,group=group,D=D,n=len(y),counts=np.bincount(label,minlength=4).tolist())
        print(rec,flush=True)
        np.savez_compressed(cache/(name+'.npz'),y=y,x=x,p=p,s=s,X=X,label=label,truth=gt[y,x])
        report.append(rec)
    assert len(report)==42
    (cache/'scenes.json').write_text(json.dumps(report,indent=2))
    print(time.perf_counter()-start)

if __name__=='__main__':main()
