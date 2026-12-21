"""Cross map-building and readout cameras. The six unavailable views stay in every row."""
from pathlib import Path
import os,cv2,json,sys
import numpy as np
import torch,gsplat
from concurrent.futures import ThreadPoolExecutor
from types import SimpleNamespace
from experiments.v3i_view import CameraMap
from experiments.v3h_render import scene,digest
from experiments.v3o_render import diagnose,metric
from experiments.v3l_score import render,fill
from experiments.v3j_score import summary
from experiments.v3j_protocol import queries,verify,lap,LAPS
from experiments.v3h_stream_report import read,publish
from splatgain.v3r_policy import CROSS,MAIN,LIMITED

C=Path(os.environ['COR'])
Q=Path(os.environ['VQ'])
P=Path(__file__).resolve().parents[1]/'results/v3r'
REF=['joint','direct','mlp','go']
MODES=['X0','L0','G1','X1']


def tasks():
    return dict(
        control=[('P0',a,m) for a in REF for m in MODES]+[('P0','limit_'+a,'X1') for a in REF[:3]],
        external=[('P1','go',m) for m in MODES],
        core=[('P1',a,m) for a in REF[:3]+MAIN for m in MODES],
        other=[('P1',a,'X1') for a in CROSS if a not in MAIN]+[('P1','limit_'+a,'X1') for a in LIMITED]
    )


def destination(n,b,a,m):
    return C/f'score/{n}/{b}/{a}/{m}'


def views(n):
    if n=='all':return dict(inside=np.load(C/'paths/all/queries.npy'))
    o=C/f'sg-v3k/center/splits/{n}'
    r=C/f'paths/{n}'
    with np.load(Q/f'run/output/poses_{n}.npz') as z:local=z['local']
    data=dict(X0=np.load(o/'queries.npy'),L0=local,G1=np.load(r/'graph.npy'),X1=np.load(r/'queries.npy'))
    assert all(np.array_equal(np.isfinite(v),np.isfinite(data['X0'])) for v in data.values())
    return data


def fingerprint(V):
    from hashlib import sha256
    return sha256(np.ascontiguousarray(V).tobytes()).hexdigest()


def source(n,b,a,K):
    base=Q/'corridor' if b=='P0' else C
    root=C/(f'sg-v3k/center/splits/{n}' if b=='P0' else f'paths/{n}')
    info,_=verify(root)
    w=base/('limit' if a.startswith('limit_') else 'maps')/str(n)
    if a=='go':
        meta=json.loads((w/'go.json').read_text())
        sha=digest(w/'GOFusion.ply')
        assert sha==meta['sha'] and meta['writes']==info['writes']
        f=scene(w/'GOFusion.ply')
        assert len(f[0])==meta['points']
        def reader(T):return render(f,SimpleNamespace(K=K,pose=T))
        details=dict(model=sha,background='',points=meta['points'],extra_points=0)
    else:
        d=w/'maps'/a
        bg=w/'maps/background.npz'
        meta=json.loads((d/'done.json').read_text())
        assert meta['version']==a and info['anchors']==meta['groups']
        reader=CameraMap(d/'field.npz',bg,K,groups=meta['groups'])
        with np.load(root/'track.npz') as z:assert np.array_equal(reader.poses,z['poses'][1::3])
        details=dict(model=digest(d/'field.npz'),background=digest(bg),points=len(reader.p[0]),extra_points=len(reader.b[0]))
        if a.startswith('limit_'):assert details['points']+details['extra_points']<=1250000
    assert all(meta[k]==info[k] for k in ('inputs','poses','fold'))
    return reader,dict(**details,track=info['poses'],inputs=info['inputs'],writes=info['writes'])


@torch.inference_mode()
def run(n,kind):
    torch.set_num_threads(1)
    cv2.setNumThreads(1)
    net=metric()
    data=views(n)
    K=np.load(C/f'paths/{n}/K.npy')
    ref=C/'indoor_check_1219/reference'
    baseline=C/'old/1/vis/joint' if n=='all' else C/f'old/{n}/vis/joint'
    template=json.loads((baseline/'rendered.json').read_text())
    assert template['gsplat']==gsplat.__version__ and template['K']==digest(C/f'paths/{n}/K.npy')
    if n=='all':
        assert kind=='coverage'
        ids=sorted(sum([list(queries(i)) for i in LAPS],[]))
        queue=[('P1',a,'inside') for a in REF+MAIN]
        template['missing']=6
        template['queries']=len(ids)
        template['inputs']=verify(C/'paths/all')[0]['inputs']
    else:
        ids=queries(n)
        queue=[('P1',a,'X1') for a in ('reviewd','reviewm')] if kind=='review' else tasks()[kind]
    current=None
    for b,a,m in queue:
        dest=destination(n,b,a,m)
        if (dest/'summary.csv').exists():continue
        if current!=(b,a):
            if current is not None:del reader
            reader,base=source(n,b,a,K)
            current=(b,a)
        assert base['inputs']==template['inputs']
        dest.mkdir(parents=True,exist_ok=True)
        V=data[m]
        scores=[];heat=[];missing=0
        with ThreadPoolExecutor(2) as pool:
            for j in range(0,len(ids),8):
                pending=[]
                for i in ids[j:j+8]:
                    if np.isfinite(V[i]).all():rgb,z=reader(V[i])
                    else:
                        rgb=np.zeros((480,640,3),'u1')
                        z=np.zeros((480,640),'f')
                        missing+=1
                    control=C/f'old/{lap(i)}/vis/joint' if n=='all' else baseline
                    pending.append((rgb,pool.submit(diagnose,(control,ref,i,rgb,z))))
                imgs=[]
                for rgb,job in pending:
                    row,grid,obs=job.result()
                    scores.append(row)
                    heat.append(grid)
                    imgs.append((obs,rgb))
                fill(net,imgs,scores)
        assert missing==template['missing'] and len(scores)==template['queries']
        meta=dict(fold=n,build=b,arm=a,readout=m,missing=missing,K=template['K'],gsplat=gsplat.__version__,
                  cameras=fingerprint(V),**base)
        result=summary(scores)
        if b=='P0' and m in ('X0','L0'):
            old,=[x for x in read(P.parent/'v3q/relocalized.csv') if x['arm']==a and
                  int(x['fold'])==n and x['localization']==('original' if m=='X0' else 'local')]
            assert all(abs(float(old[k])-result[k])<1.e-6 for k in ('valid','ok10_pct','psnr','mae_cm'))
        np.savez_compressed(dest/'grid.npz',ids=ids,cells=heat)
        publish(dest,'scores',scores)
        publish(dest,'summary',[dict(**meta,**result)])
        print(n,b,a,m,len(scores),round(result['ok10_pct'],6),flush=True)


if __name__=='__main__':run('all' if sys.argv[1]=='all' else int(sys.argv[1]),sys.argv[2])
