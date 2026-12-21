"""Score sealed fields and cache only bit-packed comparison masks outside the film subset."""
from pathlib import Path
import os,sys,time
import torch,numpy as np
from experiments.v3p_stream import GRID,SCENES,DATA,SEEDS,ARMS,load,digest
from experiments.v3p_controls import REF,directory,PUB,metric,evaluate,read,publish
from experiments.v3l_score import query_list,render,field,measured

SHOW=('coupled','mlp','direct','freeze','old')
LOG=Path(os.environ['BASE'])/'log'


@torch.inference_mode()
def mask(s,src,dest):
    row,=read(dest/'summary.csv')
    f,sha,key,n=field(src,row['arm']=='go')
    assert row['map_sha']==sha and row['track']==key and n==int(row['writes'])
    frames=[(i,v) for i,v in query_list(s) if v.pose is not None]
    parts=[]
    for (i,v),ref in zip(frames,read(dest/'per_view.csv'),strict=True):
        rgb,z=render(f,v)
        ok,gt,_=measured(v)
        pred=z[ok]
        bits=(pred>0)&(np.abs(pred-gt)<=.10)
        assert i==int(ref['index']) and int(bits.sum())==int(ref['ok10']) and len(gt)==int(ref['valid'])
        parts.append(np.packbits(bits))
    path=dest/'correct.bin'
    tmp=path.with_suffix('.tmp')
    np.concatenate(parts).tofile(tmp)
    tmp.rename(path)


def run(slot,n):
    net=metric()
    tasks=[(s,a,k) for a,k in REF+GRID for s in SCENES][slot::n]
    while tasks:
        missing=[]
        for s,a,k in tasks:
            d=DATA/f'scores/{s}/{a}_{k}'
            source=directory(s,a,k) if (a,k) in REF else DATA/f'maps/{s}/{a}_{k}'
            if (a,k) not in REF and not (source/'done.json').exists():
                missing.append((s,a,k));continue
            if not (d/'summary.csv').exists():
                assert (a,k) not in REF
                d.mkdir(exist_ok=True,parents=True)
                evaluate(s,a,k,source,d,net,save_views=a in SHOW and k in (0,11))
            result,=read(d/'summary.csv')
            original,=read(DATA/f'scores/{s}/surface_11/summary.csv')
            assert all(result[j]==original[j] for j in ('queries','track','gsplat','writes','planned','views','valid'))
            if not (d/'correct.bin').exists():mask(s,source,d)
            print(s,a,k,'scored',flush=True)
        if missing:
            done=len(list(LOG.glob('sgp_map_*.exit')))==18 and len(list(LOG.glob('sgp_pilot_*.exit')))==7
            # Additional workers can take a locked refit job while the first pool drains.
            if any(a in ('revisit','revisitmlp') for _,a,k in missing):
                done=len(list(LOG.glob('sgp_newmaps_*.exit')))==6
                if (LOG/'sgp_boost.sh').exists():done=done and len(list(LOG.glob('sgp_boost_*.exit')))==8
            if done:
                for s,a,k in missing:
                    if not (DATA/f'maps/{s}/{a}_{k}/done.json').exists():raise ValueError((s,a,k))
            time.sleep(5)
        tasks=missing


def verify():
    rows=[]
    for a in ARMS:
        for k in SEEDS:
            d=DATA/f'fit/{a}_{k}'
            net=load(a,k,'cpu')
            steps=read(d/'steps.csv')
            assert len(steps)==864 and len(set((r['scene'],r['sample']) for r in steps))==288
            assert all(r['scene'].startswith(('2_','3_')) for r in steps)
            assert np.isfinite([[float(x[t]) for t in ['edit','review','regularizer','norm']] for x in steps]).all()
            assert not (d/'resume.pt').exists()
            cnt=sum(x.numel() for x in net.parameters())
            assert cnt==42845205 and all(torch.isfinite(x).all() for x in net.parameters())
            rows.append(dict(arm=a,seed=k,parameters=cnt,steps=len(steps),model=digest(d/'model.pt'),trace=digest(d/'steps.csv')))
    publish(PUB,'models',rows)
    print('checked',len(rows),'updates',sum(r['steps'] for r in rows),flush=True)


if __name__=='__main__':
    torch.set_num_threads(1)
    if sys.argv[1]=='verify':verify()
    else:run(*map(int,sys.argv[1:]))
