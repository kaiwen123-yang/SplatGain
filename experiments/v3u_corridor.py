"""Pool the same X1 cameras as v3r. No RGB, depth, pose or per-pixel data leave the server."""
import json,sys,os
from pathlib import Path
from statistics import mean
import torch,numpy as np,cv2,gsplat
from experiments.v3r_views import source,fingerprint,CameraMap,digest,verify,queries,read,fill,metric,summary,publish
from experiments.v3e_measure import read as measurement
from experiments.v3e_paired import compare,support
from splatgain.v3.metrics import ssim
from experiments.v3u_board import OUT,ROOT,NAMES
from experiments.v3u_forks import PUB
from experiments.v3q_report import quota

NEW=[tag+a for tag in ('','limit_') for a in NAMES[1:]]
REF=['snet','smlp','limit_snet','limit_smlp','tnet','tmlp','limit_tnet','limit_tmlp','ddd','go','limit_ddd']
def old(n,a):
    b=a.removeprefix('limit_')
    if b in ('tnet','tmlp'):
        k=a.replace('tnet','selective').replace('tmlp','pool')
        return Path(os.environ['VT'])/f'boards/{n}/{k}/scores'
    if b in ('snet','smlp'):
        k=a.replace('snet','relation').replace('smlp','pool')
        return Path(os.environ['VS'])/f'boards/{n}/{k}/scores'
    return ROOT/f'score/{n}/P1/{a}/X1'

@torch.inference_mode()
def evaluate(n):
    torch.set_num_threads(1)
    cv2.setNumThreads(1)
    base=OUT/str(n)
    root=ROOT/f'paths/{n}'
    info,_=verify(root)
    K=np.load(root/'K.npy')
    poses=np.load(root/'queries.npy')
    ids=list(queries(n))
    gt=ROOT/'indoor_check_1219/reference'
    main,=read(old(n,'ddd')/'summary.csv')
    assert main['K']==digest(root/'K.npy') and main['cameras']==fingerprint(poses)
    assert main['gsplat']==gsplat.__version__ and info['inputs']==main['inputs']
    assert info['poses']==main['track']
    clock=read(old(n,'ddd')/'scores.csv')
    assert len(clock)==len(ids)
    net=metric()
    for a in NEW:
        d=base/a
        m=json.loads((d/'done.json').read_text())
        assert m['version']==a and m['inputs']==info['inputs'] and m['poses']==info['poses']
        limited=a.startswith('limit_')
        ref=ROOT/('limit' if limited else 'maps')/str(n)/'maps'
        if limited:
            prev=json.loads((ref/'limit_ddd/done.json').read_text())
            assert prev['ids']==m['ids'] and prev['sites']==m['sites']
        else:
            prev=json.loads((ref/'ddd/done.json').read_text())
            assert prev['sites']==m['sites']
            with np.load(d/'edit.npz') as f:quota(a,f['actions'],f['kept'],read(d/'events.csv'))
        bg=ref/'background.npz'
        model=d/'field.npz'
        out=d/'scores'
        out.mkdir(exist_ok=True)
        if (out/'summary.csv').exists():
            seal,=read(out/'summary.csv')
            assert seal['model']==digest(model) and seal['cameras']==main['cameras']
            continue
        cam=CameraMap(model,bg,K,groups=info['anchors'])
        with np.load(root/'track.npz') as z:assert np.array_equal(cam.poses,z['poses'][1::3])
        if limited:assert len(cam.p[0])+len(cam.b[0])<=1250000
        heat=[];rows=[];missing=0
        def blocks(x):return x.reshape(15,32,20,32).sum((1,3)).astype('u2')
        for j in range(0,len(ids),8):
            imgs=[]
            for i in ids[j:j+8]:
                if np.isfinite(poses[i]).all():
                    rgb,z=cam(poses[i])
                else:
                    rgb=np.zeros((480,640,3),'u1')
                    z=np.zeros((480,640),'f')
                    missing+=1
                obs=measurement(gt/str(i),(480,640,3),'u1')
                mm=measurement(gt/f'{i}.depth',(480,640),'<u2')
                ctx=support(mm)
                part=compare(ctx,z,z)[0]['sg']
                orig=clock[len(rows)]
                assert i==int(orig['index']) and int(orig['valid'])==part['valid']
                assert np.isfinite(z).all() and z.min()>=0
                good=ctx[0]&(z>0)&(abs(z-mm*.001)<=.10)
                assert good.sum()==part['ok10']
                rows.append(dict(index=i,**part,channels=rgb.size,sse=int(np.square(obs.astype('i4')-rgb).sum(dtype='i8')),
                           ssim=ssim(obs.astype('f')/255.,rgb.astype('f')/255.)))
                heat.append(np.stack([blocks(ctx[0]),blocks(good)]))
                imgs.append((obs,rgb))
            fill(net,imgs,rows)
        assert missing==int(main['missing']) and len(rows)==len(ids)
        hdr=dict(fold=n,arm=a,model=digest(model),cameras=main['cameras'],points=len(cam.p[0]),extra_points=len(cam.b[0]),
                 missing=missing,inputs=info['inputs'],track=info['poses'],weights=m['model'],**summary(rows))
        np.savez_compressed(out/'grid.npz',ids=ids,cells=heat)
        publish(out,'scores',rows)
        publish(out,'summary',[hdr])
        print(a,n,hdr['ok10_pct'],hdr['psnr'],flush=True)
        del cam

def collect():
    output=[];receipts=[];counts=[]
    for n in (1,2,3):
        rows=read(OUT/str(n)/'decisions.csv')
        assert [r['arm'] for r in rows]==list(NAMES)
        for r in rows:
            assert int(r['retained'])==48*int(r['blocks']) and int(r['writes'])==64*int(r['blocks'])
        counts.extend(rows)
    for a in NEW+REF:
        full=[];m=[];cs=[];miss=0
        for n in (1,2,3):
            d=old(n,a) if a in REF else OUT/str(n)/a/'scores'
            hdr,=read(d/'summary.csv')
            ref,=read(old(n,'ddd')/'summary.csv')
            assert all(hdr[t]==ref[t] for t in ('inputs','track','cameras','valid','missing','views'))
            data=[{k:float(v) for k,v in t.items()} for t in read(d/'scores.csv')]
            assert [int(r['index']) for r in data]==list(queries(n))
            assert abs(summary(data)['ok10_pct']-float(hdr['ok10_pct']))<1.e-7
            m.append(int(hdr['points']));cs.append(int(hdr['extra_points']))
            receipts.append(dict(arm=a,**{k:hdr[k] for k in ('fold','model','inputs','cameras','track','views','missing')}))
            miss+=int(hdr['missing'])
            output.append(dict(fold=n,arm=a,points=m[-1]+cs[-1],missing=int(hdr['missing']),**summary(data)))
            full.extend(data)
        assert len(full)==1158 and miss==6 and sum(t['valid'] for t in full)==182225898
        output.append(dict(fold=0,arm=a,points=mean(m)+mean(cs),missing=miss,**summary(full)))
        print(a,output[-1]['ok10_pct'])
    publish(PUB,'corridor',output)
    publish(PUB,'corridor_receipts',receipts)
    publish(PUB,'decisions',counts)

if __name__=='__main__':
    if sys.argv[1]=='collect':collect()
    else:
        import fcntl
        fold=int(sys.argv[1])
        assert fold in (1,2,3)
        with (OUT/str(fold)/'render.lock').open('a') as lock:
            fcntl.flock(lock,fcntl.LOCK_EX)
            evaluate(fold)
