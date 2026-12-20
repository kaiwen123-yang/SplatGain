"""Score sealed maps in bounded batches. Cache only 20 by 15 success grids for private views."""
import os,sys,json,time
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import cv2
import numpy as np
import torch
import gsplat
from experiments.v3m_controls import metric
from experiments.v3l_score import fill
from experiments.v3j_protocol import queries
from experiments.v3i_view import CameraMap
from experiments.v3h_stream_report import publish
from experiments.v3h_render import decode,digest
from experiments.v3e_measure import read
from experiments.v3e_paired import compare,support
from experiments.v3j_score import summary
from splatgain.v3.metrics import ssim

FIRST=['joint','analytic','additive','free','analyticfree','noroll','nointeraction','coupled','coupledopt','limit_joint','limit_analytic']
SECOND=['mlp','previous','shuffled','short','mlpfree','analyticnoroll','coupledmlp','planeonly','poseonly','limit_mlp','limit_previous']
ARMS=FIRST+SECOND


def diagnose(args):
    base,refs,k,rgb,z=args
    obs=read(refs/str(k),(480,640,3),'u1')
    mm=read(refs/f'{k}.depth',(480,640),'<u2')
    context=support(mm)
    valid=context[0]
    if not np.isfinite(z).all() or z.min()<0:raise ValueError('bad rendered depth')
    control=decode(base,k)[1]
    parts,_=compare(context,z,control)
    quality=dict(channels=rgb.size,sse=int(np.square(obs.astype('i4')-rgb).sum(dtype=np.int64)),
                 ssim=ssim(obs.astype('f')/255.,rgb.astype('f')/255.))
    gt=mm*.001
    def correct(d):return valid&(d>0)&(abs(d-gt)<=.10)
    old=correct(control)
    new=correct(z)
    def blocks(x):return x.reshape(15,32,20,32).sum((1,3)).astype('u2')
    flips=dict(recovered=int((~old&new).sum()),damaged=int((old&~new).sum()),
          changed=int((valid&(((z>0)!=(control>0))|((z>0)&(control>0)&(abs(z-control)>=.01)))).sum()))
    return dict(index=k,**parts['sg'],**quality,**flips),np.stack([blocks(valid),blocks(new)]),obs


@torch.inference_mode()
def score(n,key,net):
    cor=Path(os.environ['COR'])
    root=cor/f'sg-v3k/center/splits/{n}'
    work=cor/('limit' if key.startswith('limit_') else 'maps')/str(n)
    dest=work/'vis'/key
    if (dest/'summary.csv').is_file():return
    dest.mkdir(parents=True,exist_ok=True)
    folder=work/'maps'/key
    model=folder/'field.npz'
    bg=work/'maps/background.npz'
    header=json.loads((folder/'done.json').read_text())
    control=cor/f'maps/{n}/vis/dual'
    base=json.loads((control/'rendered.json').read_text())
    cameras=np.load(root/'queries.npy')
    if (header['inputs']!=base['inputs'] or header['poses']!=base['track'] or header['version']!=key or
            digest(root/'queries.npy')!=base['views'] or digest(root/'K.npy')!=base['K']):
        raise ValueError('wrong fold or query set')
    renderer=CameraMap(model,bg,np.load(root/'K.npy'),groups=header['groups'])
    with np.load(root/'track.npz') as p:
        if not np.array_equal(p['poses'][1::3],renderer.poses):raise ValueError('changed poses')
    ref=cor/'indoor_check_1219/reference'
    frames=queries(n)
    missing=0
    scores=[]
    heat=[]
    with ThreadPoolExecutor(2) as pool:
        for pos in range(0,len(frames),8):
            pending=[]
            for k in frames[pos:pos+8]:
                if np.isfinite(cameras[k]).all():rgb,z=renderer(cameras[k])
                else:
                    rgb=np.zeros((480,640,3),'u1')
                    z=np.zeros((480,640),'f')
                    missing+=1
                pending.append((rgb,pool.submit(diagnose,(control,ref,k,rgb,z))))
            images=[]
            for rgb,future in pending:
                row,grid,obs=future.result()
                heat.append(grid)
                scores.append(row)
                images.append((obs,rgb))
            fill(net,images,scores)
            if pos%120==0:print(n,key,pos,flush=True)
    if missing!=base['missing'] or len(scores)!=base['queries']:raise ValueError('query mismatch')
    meta=dict(model=digest(model),views=base['views'],K=base['K'],gsplat=gsplat.__version__,queries=len(frames),
              missing=missing,points=len(renderer.p[0]),extra_points=len(renderer.b[0]),background=digest(bg),
              fold=n,arm=key,inputs=base['inputs'],track=base['track'])
    if meta['gsplat']!=base['gsplat']:raise ValueError('renderer mismatch')
    if key.startswith('limit_') and meta['points']+meta['extra_points']>1250000:raise ValueError('exceeds budget')
    np.savez_compressed(dest/'grid.npz',ids=frames,cells=heat)
    publish(dest,'scores',scores)
    (dest/'rendered.json').write_text(json.dumps(meta))
    record=dict(fold=n,arm=key,geometry=meta['points'],colour=meta['extra_points'],missing=missing,**summary(scores))
    publish(dest,'summary',[record])
    print('sealed',n,key,record['mae_cm'],record['ok10_pct'],record['psnr'],flush=True)


def work(n,slot):
    net=metric()
    for name in (FIRST if slot==0 else SECOND):
        category='limit' if name.startswith('limit_') else 'maps'
        receipt=Path(os.environ['COR'])/category/str(n)/'maps'/name/'done.json'
        job='fields'
        status=Path(os.environ['BASE'])/f'log/sgn_{job}_{n}.exit'
        while not receipt.exists():
            if status.exists():raise ValueError('missing sealed map')
            time.sleep(3)
        score(n,name,net)


if __name__=='__main__':work(*map(int,sys.argv[1].split('_')))
