"""Compare editing with ordinary fusion after both received exactly the same motion updates."""
from pathlib import Path
import os,sys,time
import numpy as np
import torch,cv2
from experiments.v3o_replay import DATA,ROOT,PUB,CONTROLS,engine,read,publish,setup
from experiments.v3l_score import field,query_list,render,measured


@torch.inference_mode()
def run(s):
    setup()
    torch.set_num_threads(1)
    cv2.setNumThreads(1)
    refs=[(i,q) for i,q in query_list(s) if q.pose is not None]
    def readout(a,k):
        root=DATA if a=='directtrust' else ROOT
        name=a+'_'+str(k)
        score=root/f'scores/{s}/{name}'
        if not (score/'summary.csv').exists():return None
        folder=root/f'maps/{s}/{name}'
        model,sha,track,frames=field(folder,False)
        row,=read(score/'summary.csv')
        assert row['map_sha']==sha and row['track']==track and int(row['writes'])==frames
        masks=[]
        for (i,q),rec in zip(refs,read(score/'per_view.csv'),strict=True):
            _,z=render(model,q)
            valid,gt,_=measured(q)
            depth=z[valid]
            good=(depth>0)&(np.abs(depth-gt)<=.10)
            assert i==int(rec['index']) and int(good.sum())==int(rec['ok10']) and len(gt)==int(rec['valid'])
            masks.append(np.packbits(good))
        return np.concatenate(masks),row

    tasks=[('directtrust',0)]+CONTROLS
    masks={}
    while len(masks)<len(tasks):
        for a,k in tasks:
            if (a,k) in masks:continue
            value=readout(a,k)
            if value is not None:masks[a,k]=value
        if len(masks)<len(tasks):
            logs=Path(os.environ['BASE'])/'log'
            if len(list(logs.glob('sgo_commonpose_*.exit')))==12:
                missing=[(a,k) for a,k in tasks if (a,k) not in masks]
                if any(not (ROOT/f'scores/{s}/{a}_{k}/summary.csv').exists() for a,k in missing):raise ValueError(missing)
            time.sleep(6)
    ref,baseline=masks['plain',0]
    rows=[]
    for (a,k),(mask,v) in masks.items():
        if a=='plain':continue
        assert all(v[t]==baseline[t] for t in ['queries','valid','track','views'])
        n=int(v['valid'])
        up=int(np.unpackbits(mask&~ref).sum())
        down=int(np.unpackbits(ref&~mask).sum())
        assert abs(float(v['ok10_pct'])-float(baseline['ok10_pct'])-100*(up-down)/n)<1.e-8
        rows.append(dict(scene=s,arm={'directtrust':'direct','mlptrust':'mlp','trust':'surface'}[a],seed=k,
                  valid=n,corrected=up,damaged=down,positive_pp=100*up/n,negative_pp=100*down/n,net_pp=100*(up-down)/n,
                  map_sha=v['map_sha'],plain_sha=baseline['map_sha']))
    publish(DATA/'output','motion_pixels_'+s,sorted(rows,key=lambda r:(r['arm'],r['seed'])))
    print(s,len(rows),flush=True)


def collect():
    receipts={(r['scene'],r['arm'],r['seed']):r for r in read(PUB/'transfer.csv')}
    rows=sum([read(DATA/f'output/motion_pixels_{s}.csv') for s in engine.SCENES],[])
    assert len(rows)==len({(r['scene'],r['arm'],r['seed']) for r in rows})==49
    for r in rows:
        v=receipts[r['scene'],r['arm'],r['seed']]
        ref=receipts[r['scene'],'plain','0']
        assert v['map_sha']==r['map_sha'] and ref['map_sha']==r['plain_sha']
        assert v['shared_motion']==ref['shared_motion']
        assert abs(float(v['shared_ok10_pct'])-float(ref['shared_ok10_pct'])-float(r['net_pp']))<1.e-8
    publish(PUB,'transfer_pixels',rows)
    for dev in [True,False]:
        for a in ['surface','mlp','direct']:
            part=[r for r in rows if r['scene'].startswith('1_')==dev and r['arm']==a]
            print(dev,a,*[round(float(np.mean([float(r[k]) for r in part])),6)
                          for k in ('positive_pp','negative_pp','net_pp')])


if __name__=='__main__':
    if sys.argv[1]=='collect':collect()
    else:run(sys.argv[1])
