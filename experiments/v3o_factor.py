"""Post-hoc interventions on sealed corridor decisions, changing only the terminal UID rows."""
from pathlib import Path
from collections import Counter,defaultdict
import json,os,sys
import numpy as np
import torch
from experiments.v3i_view import CameraMap
from experiments.v3h_render import digest
from experiments.v3j_protocol import queries
from experiments.v3e_measure import read as load_depth
from experiments.v3e_paired import support
from experiments.v3h_stream_report import read,publish

COR=Path(os.environ['COR'])
OUT=Path(os.environ['DATA'])/'output'
NAMES=['none','small','large','surface','pair']
PAIRS=[('surface','none'),('small','none'),('large','none'),('surface','small'),
       ('surface','large'),('surface','pair'),('pair','none')]


def membership(p,sites):
    with np.load(p/'edit.npz') as z:
        w,a,o=z['weights'],z['kept'],z['owner']
    key=(np.arange(len(sites))[:,None],o)
    sizes=np.where((o>=0)&(a[key]>=0),2*w[key],0)
    assert sizes.shape==sites.shape and np.all((sizes>0).sum(1)==48)
    return sizes


def rows(p,sites,offsets):
    ids=(sites+offsets[:-1,None]).ravel()
    with np.load(p/'field.npz') as z:
        assert np.array_equal(z['offsets'],offsets)
        return np.column_stack([z[k][ids] for k in ('center','quat','log_scale','opacity_logit','rgb','counts')])


def variants(root,n):
    maps=root/'maps'
    with np.load(Path(os.environ['PRIOR'])/f'corridor/maps/{n}/pairs.npz') as z:sites=z['ids']
    with np.load(maps/'surface/field.npz') as z:offsets=z['offsets']
    assert sites.shape==(len(offsets)-1,204)
    original=[]
    for j,row in enumerate(sites):
        with np.load(root/'pack'/f'{j}.npz') as z:
            block=z['points']
            assert len(block)==offsets[j+1]-offsets[j] and len(np.unique(row))==204
            assert min(row)>=0 and max(row)<len(block)
            original.append(block[row])
    original=np.concatenate(original)
    sizes=membership(maps/'surface',sites).ravel()
    fixed=membership(maps/'pair',sites).ravel()
    assert fixed.max()==2
    variable=rows(maps/'surface',sites,offsets)
    paired=rows(maps/'pair',sites,offsets)
    assert np.array_equal(variable[sizes==0],original[sizes==0])
    assert np.array_equal(paired[fixed==0],original[fixed==0])
    idx=(sites+offsets[:-1,None]).ravel()
    assert len(idx)==len(np.unique(idx))
    def cuda(r):
        p=torch.as_tensor(np.ascontiguousarray(r),dtype=torch.float32,device='cuda')
        return p[:,:3],p[:,3:7],p[:,7:10].exp(),p[:,10].sigmoid(),p[:,11:14]
    choices=[original,np.where((sizes==2)[:,None],variable,original),
             np.where((sizes>=4)[:,None],variable,original),variable,paired]
    counts=dict(candidates=len(idx),geometry=int(offsets[-1]),small=int((sizes==2).sum()),
       large=int((sizes>=4).sum()),same_location=int(((sizes>0)&(fixed>0)).sum()),
       field_difference=int((variable[:,:14]!=paired[:,:14]).any(1).sum()))
    return torch.as_tensor(idx,dtype=torch.long,device='cuda'),[cuda(x) for x in choices],counts


@torch.inference_mode()
def run(n,shard):
    torch.set_num_threads(1)
    root=COR/f'maps/{n}'
    base=COR/f'sg-v3k/center/splits/{n}'
    cameras=np.load(base/'queries.npy')
    score={}
    for arm in ('surface','pair'):
        p=root/'vis'/arm
        meta=json.loads((p/'rendered.json').read_text())
        assert digest(root/'maps'/arm/'field.npz')==meta['model']
        assert digest(base/'queries.npy')==meta['views'] and digest(base/'K.npy')==meta['K']
        score[arm]={int(x['index']):x for x in read(p/'scores.csv')}
    ix,states,counts=variants(root,n)
    view=CameraMap(root/'maps/surface/field.npz',root/'maps/background.npz',
                   np.load(base/'K.npy'),groups=counts['candidates']//204)
    for x,y in zip(view.p,states[3],strict=True):assert torch.equal(x[ix],y)
    totals=defaultdict(Counter)
    frames=queries(n)[shard::2]
    for j,k in enumerate(frames):
        mm=load_depth(COR/'indoor_check_1219/reference'/f'{k}.depth',(480,640),'<u2')
        valid,gt,edge=support(mm)
        zs={}
        good={}
        for a,values in zip(NAMES,states,strict=True):
            if np.isfinite(cameras[k]).all():
                for x,y in zip(view.p,values,strict=True):x[ix]=y
                rgb,z=view(cameras[k])
                z=z[valid]
            else:z=np.zeros(len(gt),'f')
            assert np.isfinite(z).all() and z.min()>=0
            zs[a]=z
            good[a]=(z>0)&(np.abs(z-gt)<=.10)
            if a in score:
                row=score[a][k]
                assert int(row['valid'])==len(gt) and int(row['ok10'])==int(good[a].sum())
                assert abs(float(row['abs_m'])-np.abs(z[z>0]-gt[z>0]).sum())<1.e-5
        for a,b in PAIRS:
            hit=good[a]&~good[b]
            hurt=good[b]&~good[a]
            changed=((zs[a]>0)!=(zs[b]>0))|(np.abs(zs[a]-zs[b])>=.01)
            gain=zs[a]>0
            loss=zs[b]>0
            cost=np.where(loss,np.minimum(1.,np.abs(zs[b]-gt)),1.)-np.where(gain,np.minimum(1.,np.abs(zs[a]-gt)),1.)
            delta=int(hit.sum())-int(hurt.sum())
            totals[a,b].update(dict(views=1,valid=len(gt),baseline_ok=int(good[b].sum()),correct=int(hit.sum()),
                harm=int(hurt.sum()),edge=int(edge.sum()),edge_correct=int((hit&edge).sum()),edge_harm=int((hurt&edge).sum()),
                changed_cm=int(changed.sum()),gain_m=float(cost.sum()),won=int(delta>0),lost=int(delta<0)))
        if not j%50:print(n,shard,j,counts,flush=True)
    publish(OUT,f'factor_{n}_{shard}',[dict(fold=n,arm=a,control=b,**counts,**v) for (a,b),v in totals.items()])


def collect():
    rows=[]
    for n in (1,2,3):
        halves=[read(OUT/f'factor_{n}_{i}.csv') for i in [0,1]]
        for (a,b),left,right in zip(PAIRS,*halves,strict=True):
            r={}
            for k in left:
                if k in ['fold','arm','control','candidates','geometry','small','large','same_location','field_difference']:
                    assert left[k]==right[k]
                    r[k]=left[k]
                else:
                    typ=float if k=='gain_m' else int
                    r[k]=typ(left[k])+typ(right[k])
            assert (r['arm'],r['control'])==(a,b) and r['views']==len(queries(n))
            r['net']=r['correct']-r['harm']
            rows.append(r)
        block={(r['arm'],r['control']):r for r in rows if int(r['fold'])==n}
        for k in ['net','gain_m']:
            for c in ['small','large','pair']:
                assert abs(block['surface',c][k]+block[c,'none'][k]-block['surface','none'][k])<1.e-5
    publish(Path('results/v3o'),'factor',rows)
    for a,b in PAIRS:
        group=[r for r in rows if r['arm']==a and r['control']==b]
        print(a,b,*[sum(r[k] for r in group) for k in ('correct','harm','net','edge_correct','edge_harm','changed_cm','gain_m','won','lost')])


if __name__=='__main__':
    if sys.argv[1]=='collect':collect()
    else:run(*map(int,sys.argv[1].split('_')))
