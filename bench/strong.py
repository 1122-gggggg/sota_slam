"""Additional frozen stereo scorer. Train entirely outside the query dataset."""
from audit import *
from stereo import images,cv2

def sgbm(L,R,D):
    n=(D+15)//16*16
    def run(l,r):
        stereo=cv2.StereoSGBM_create(minDisparity=0,numDisparities=n,blockSize=5,
                P1=8*25,P2=32*25,disp12MaxDiff=1,preFilterCap=31,uniquenessRatio=5,
                speckleWindowSize=0,mode=cv2.STEREO_SGBM_MODE_SGBM)
        return stereo.compute(l,r).astype(np.float32)/16
    return run(L,R),run(R[:,::-1],L[:,::-1])[:,::-1]


def features():
    extra=[]
    for ds,name,group,L,R,D,_,_ in images():
        a,b=sgbm(L,R,D)
        v=np.load(cache/(name+'.npz'))
        x,y,p=v['x'],v['y'],v['p']
        q=a[y,x]
        dx=np.abs(p-q[:,None])
        back=b[y[:,None],x[:,None]-p]
        dy=np.abs(p-back)
        extra.append(np.column_stack([q,q<0,dx,dy,back<0]))
    np.save(cache/'sgbm.npy',np.concatenate(extra))


def train():
    scenes,X,y,s,idx,_=arrays()
    X=np.column_stack([X,np.load(cache/'sgbm.npy')])
    ds=np.array([r['ds'] for r in scenes])[idx]
    for d in ('M','E'):
        train=ds!=d
        model=HistGradientBoostingClassifier(max_iter=80,max_leaf_nodes=15,
            early_stopping=False,learning_rate=.1,l2_regularization=1.,random_state=77)
        model.fit(X[train],y[train])
        np.save(cache/('strong'+d+'.npy'),model.predict_proba(X[~train]))
        print("trained for",d,flush=True)

if __name__=='__main__':
    features()
    train()
