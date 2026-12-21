"""Paired width and opacity swap in common retained rows. No change of centres or row count."""
from pathlib import Path
from collections import Counter
from hashlib import sha256
import cv2,numpy as np
import torch,os,json
from experiments.v3q_protocol import PUB,DATA,read,publish,digest
from experiments.v3i_view import CameraMap
from experiments.v3e_measure import read as unpack
from experiments.v3e_paired import support
from experiments.v3j_protocol import queries

COR=Path(os.environ['COR'])


def locate(n):
    d=COR/f'maps/{n}/maps'
    with np.load(Path(os.environ['PRIOR'])/f'corridor/maps/{n}/pairs.npz') as f:
        q=f['ids'].astype('<i8')
        sites=sha256(q.tobytes()+f['sources'].astype('<i8').tobytes()).hexdigest()
    out=[]
    for a in ('joint','direct'):
        h=json.loads((d/a/'done.json').read_text())
        assert h['sites']==sites
        with np.load(d/a/'edit.npz') as f:out.append(f['kept'])
    mask=(out[0]==2)&(out[1]==1)
    idx=np.where(mask.repeat(2,axis=1))
    data={}
    for a in ('joint','direct'):
        with np.load(d/a/'field.npz') as z:
            ix=z['offsets'][idx[0]]+q[idx]
            assert len(set(ix))==len(ix)
            data[a]=(ix,z['log_scale'][ix,:2],z['opacity_logit'][ix])
    assert np.allclose(data['joint'][1]-data['direct'][1],.39,atol=1.e-6,rtol=0)
    assert np.allclose(data['joint'][2]-data['direct'][2],1.30,atol=1.e-6,rtol=0)
    return data


@torch.inference_mode()
def run(n,a,b,data):
    d=COR/f'maps/{n}'
    f=COR/f'sg-v3k/center/splits/{n}'
    target=d/f'vis/{a}'
    meta=json.loads((target/'rendered.json').read_text())
    assert digest(d/f'maps/{a}/field.npz')==meta['model']
    assert digest(f/'queries.npy')==meta['views']
    cams=np.load(f/'queries.npy')
    groups=json.loads((d/f'maps/{a}/done.json').read_text())['groups']
    view=CameraMap(d/f'maps/{a}/field.npz',d/'maps/background.npz',np.load(f/'K.npy'),groups=groups)
    index=torch.tensor(data[a][0],device='cuda')
    actual=(view.p[2][index,:2].clone(),view.p[3][index].clone())
    alternative=(torch.as_tensor(data[b][1],device='cuda').exp(),torch.as_tensor(data[b][2],device='cuda').sigmoid())
    values=Counter()
    for i,row in zip(queries(n),read(target/'scores.csv'),strict=True):
        assert i==int(row['index'])
        ref=COR/'indoor_check_1219/reference'
        valid,gt,edge=support(unpack(ref/f'{i}.depth',(480,640),'<u2'))
        rgb=unpack(ref/str(i),(480,640,3),'u1')
        def frame(control):
            if np.isfinite(cams[i]).all():
                view.p[2][index,:2]=control[0]
                view.p[3][index]=control[1]
                color,z=view(cams[i])
                depth=z[valid]
            else:
                color=np.zeros_like(rgb)
                depth=np.zeros_like(gt)
            hit=depth>0
            err=np.abs(depth-gt)
            return hit&(err<=.1),float(np.where(hit,np.minimum(1.,err),1.).sum()),int(np.square(color.astype('i4')-rgb).sum(dtype=np.int64))
        base,loss,sse=frame(actual)
        change,new,other=frame(alternative)
        assert int(base.sum())==int(row['ok10']) and sse==int(row['sse']) and abs(loss-float(row['capped_m']))<1.e-5
        fixed=change&~base
        harm=base&~change
        delta=int(fixed.sum())-int(harm.sum())
        values.update(dict(views=1,valid=len(gt),fixed=int(fixed.sum()),damaged=int(harm.sum()),net=delta,
                     edge_net=int((fixed&edge).sum())-int((harm&edge).sum()),gain_m=loss-new,sse_before=sse,sse_after=other,
                     won=int(delta>0),lost=int(delta<0)))
    print(n,a,b,len(index),dict(values),flush=True)
    return dict(fold=n,base=a,supplied_by=b,changed_uids=len(index),**values)


if __name__=='__main__':
    cv2.setNumThreads(1)
    torch.set_num_threads(1)
    rows=[]
    for n in (1,2,3):
        data=locate(n)
        for a,b in [('joint','direct'),('direct','joint')]:rows.append(run(n,a,b,data))
    publish(PUB,'width_swap',rows)
