"""Fixed ONNX HITNet (Scene Flow release) as independent image evidence."""
from strong import *
import onnxruntime as ort
import hashlib, zipfile
model=root/'data/hitnet_small.onnx'


def compute():
    assert hashlib.sha256(model.read_bytes()).hexdigest()=='67df2f91798a169ab8113574f122a07403197e21b9d3dc71029cebd06d96284c'
    opts=ort.SessionOptions()
    opts.enable_cpu_mem_arena=False
    opts.enable_mem_pattern=False
    opts.intra_op_num_threads=1
    opts.inter_op_num_threads=1
    s=ort.InferenceSession(str(model),opts,providers=['CPUExecutionProvider'])
    scenes=json.loads((cache/'scenes.json').read_text())
    extra=[]
    with zipfile.ZipFile(root/'data/MiddEval3-data-Q.zip') as f:
        for info in scenes:
            name=info['name']
            def rgb(j):
                path=f'im{j}.png'
                if info['ds']=='M':
                    buf=f.read(f'MiddEval3/trainingQ/{name}/'+path)
                    bgr=cv2.imdecode(np.frombuffer(buf,np.uint8),cv2.IMREAD_COLOR)
                else:
                    bgr=cv2.imread(str(root/'data/eth'/name/path))
                return cv2.cvtColor(bgr,cv2.COLOR_BGR2RGB)
            L,R=rgb(0),rgb(1)
            h,w=L.shape[:2]
            image=np.concatenate([cv2.resize(v,(320,240)) for v in (L,R)],axis=2)
            x=image.transpose(2,0,1)[None].astype(np.float32)/255.
            a,b=s.run(['reference_output_disparity','secondary_output_disparity'],{'input':x})
            a,b=[cv2.resize(v.squeeze(),(w,h))*(w/320) for v in (a,b)]
            v=np.load(cache/(name+'.npz'))
            y,xx,p=v['y'],v['x'],v['p']
            q=a[y,xx]
            back=b[y[:,None],xx[:,None]-p]
            delta=np.abs(q[:,None]-p)
            extra.append(np.column_stack([q,delta,np.abs(back-p)]))
            print(name,round(float(np.median(q)),2),round(float(np.median(back)),2),flush=True)
    np.save(cache/'deep.npy',np.concatenate(extra))


def train_deep():
    scenes,X,y,s,idx,_=arrays()
    X=np.column_stack([X,np.load(cache/'deep.npy')])
    ds=np.array([r['ds'] for r in scenes])[idx]
    for d in ('M','E'):
        train=ds!=d
        model=HistGradientBoostingClassifier(max_iter=80,max_leaf_nodes=15,
            early_stopping=False,learning_rate=.1,l2_regularization=1.,random_state=77)
        model.fit(X[train],y[train])
        np.save(cache/('deep'+d+'.npy'),model.predict_proba(X[~train]))
        print("trained for",d,flush=True)


if __name__=='__main__':
    compute()
    train_deep()
