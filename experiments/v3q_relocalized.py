"""Re-read immutable fields under common alternate localization; never refit on the query."""
import cv2,json,os,sys
from pathlib import Path
import numpy as np
import torch
from types import SimpleNamespace
from experiments.v3q_loop import ROOT,OUT,PUB
from experiments.v3q_protocol import read,publish,digest
from experiments.v3i_view import CameraMap
from experiments.v3l_score import field,render,fill
from experiments.v3h_render import scene
from experiments.v3o_render import diagnose,metric
from experiments.v3j_score import summary
from experiments.v3j_protocol import queries

COR=Path(os.environ['COR'])
REF=('coupled','adaptive','go')
NEW=('joint','direct','mlp','skip')


@torch.inference_mode()
def run(n,arms):
    torch.set_num_threads(1)
    cv2.setNumThreads(1)
    net=metric()
    p=ROOT/f'center/splits/{n}'
    K=np.load(p/'K.npy')
    saved=np.load(p/'queries.npy')
    d=COR/f'maps/{n}'
    out=COR/'indoor_check_1219/reference'
    with np.load(OUT/f'poses_{n}.npz') as z:views={k:z[k] for k in z.files}
    assert all(np.array_equal(np.isfinite(saved),np.isfinite(x)) for x in views.values())
    valid=queries(n)
    for a in arms:
        if a=='go':
            model=scene(d/'GOFusion.ply')
            sha=digest(d/'GOFusion.ply')
            def reader(T):return render(model,SimpleNamespace(K=K,pose=T))
        else:
            folder=d/'maps'/a
            meta=json.loads((folder/'done.json').read_text())
            source=json.loads((p/'sealed.json').read_text())
            assert meta['inputs']==source['inputs'] and meta['poses']==source['poses']
            sha=digest(folder/'field.npz')
            reader=CameraMap(folder/'field.npz',d/'maps/background.npz',K,groups=meta['groups'])
        for condition,V in views.items():
            key=OUT/f'posecheck_{a}_{n}_{condition}.csv'
            if key.exists():continue
            rows=[]
            images=[]
            for pos,k in enumerate(valid):
                if np.isfinite(V[k]).all():rgb,depth=reader(V[k])
                else:rgb,depth=np.zeros((480,640,3),'u1'),np.zeros((480,640),'f')
                row,_,obs=diagnose((d/'vis/coupled',out,k,rgb,depth))
                rows.append(row)
                images.append((obs,rgb))
                if len(images)==8 or pos==len(valid)-1:
                    fill(net,images,rows)
                    images=[]
            publish(OUT,key.stem,rows)
            (key.with_suffix('.sha')).write_text(sha)
            print(n,a,condition,summary(rows)['ok10_pct'],flush=True)


def collect():
    rows=[]
    for a in REF+NEW:
        for mode in ['original','local','guarded']:
            total=[]
            for n in (1,2,3):
                b=COR/f'maps/{n}/vis/{a}'
                meta=json.loads((b/'rendered.json').read_text())
                f=OUT/f'posecheck_{a}_{n}_{mode}.csv'
                src=read(b/'scores.csv')
                q=src if mode=='original' else read(f)
                if mode!='original':assert f.with_suffix('.sha').read_text()==meta['model']
                assert [(t['index'],t['valid']) for t in src]==[(t['index'],t['valid']) for t in q]
                records=[{k:float(x) for k,x in t.items()} for t in q]
                s=summary(records)
                rows.append(dict(arm=a,localization=mode,fold=n,missing=meta['missing'],**s))
                total.extend(records)
            rows.append(dict(arm=a,localization=mode,fold=0,missing=6,**summary(total)))
            print(a,mode,*[round(rows[-1][t],6) for t in ['ok10_pct','mae_cm','miss_pct','psnr']])
    assert len(rows)==84
    publish(PUB,'relocalized',rows)


if __name__=='__main__':
    if sys.argv[1]=='collect':collect()
    else:run(int(sys.argv[1]),REF if sys.argv[2]=='ref' else NEW)
