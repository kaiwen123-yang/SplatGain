"""Same terminal UID set. Replace only shared plane updates on groups of four or more."""
import os,sys,json
from pathlib import Path
from collections import Counter
import numpy as np
import torch
from experiments.v3o_board import make,write,prepare,materialize,Packets
from experiments.v3o_factor import COR,OUT,CameraMap,digest,queries,load_depth,support,read,publish

PUB=Path('results/v3o')


@torch.inference_mode()
def build(n):
    root=COR/f'maps/{n}'
    data=Packets(COR/f'sg-v3k/center/splits/{n}',root)
    with np.load(Path(os.environ['PRIOR'])/f'corridor/maps/{n}/pairs.npz') as z:sites,src=z['ids'],z['sources']
    with np.load(root/'maps/surface/edit.npz') as z:
        size,owner,keep=z['weights'],z['owner'],z['kept']
    targeted=(size>1)&(keep>=7)
    indices=[]
    original=[]
    alternate=[]
    changed=[]
    for j in np.flatnonzero(targeted.any(1)):
        p,ids,slots,alt,x,rev,_,field=make(data,j,sites=sites[j],review=True,with_field=True)
        f,q,k=prepare(field,x,rev,src[j])
        assert np.array_equal(f['owner'].numpy(),owner[j]) and np.array_equal(f['weight'].numpy(),size[j])
        choose=torch.from_numpy(keep[j].astype('i8'))
        redo=choose.clone()
        sub=torch.from_numpy(targeted[j])
        permit=f['valid'][sub,:7]
        assert permit.any(1).all()
        redo[sub]=f['direct'][sub,:7].masked_fill(~permit,-torch.inf).argmax(1)
        assert torch.equal(choose>=0,redo>=0)
        def reconstruct(plan):
            values,codes=materialize(f,q,k,plan)
            assert int((codes>=0).sum())==48
            return write(p,ids,slots,alt,dict(act=codes+1,points=values,revoke=codes==0),allow_skip=True)
        a,b=reconstruct(choose),reconstruct(redo)
        select=(owner[j]>=0)&targeted[j,owner[j].clip(min=0)]
        idx=ids[select]
        assert len(idx)==int(2*size[j,targeted[j]].sum())
        assert np.isin(np.where((a!=b).any(1))[0],idx).all()
        indices.extend(data.offsets[j]+idx)
        original.extend(a[idx])
        alternate.extend(b[idx])
        changed.extend(redo[sub].tolist())
    index=np.asarray(indices)
    before,after=np.stack(original),np.stack(alternate)
    assert len(index)==len(set(index)) and (before[:,:14]!=after[:,:14]).any(1).all()
    np.savez(OUT/f'switch_{n}.npz',idx=index,before=before,after=after,other=np.bincount(changed,minlength=7))
    print(n,len(changed),len(indices),flush=True)


@torch.inference_mode()
def render(n,half):
    root=COR/f'maps/{n}'
    source=root/'maps/surface/field.npz'
    base=COR/f'sg-v3k/center/splits/{n}'
    views=np.load(base/'queries.npy')
    orig=root/'vis/surface'
    meta=json.loads((orig/'rendered.json').read_text())
    assert digest(source)==meta['model'] and digest(base/'queries.npy')==meta['views']
    refs={int(r['index']):r for r in read(orig/'scores.csv')}
    with np.load(OUT/f'switch_{n}.npz') as v:
        idx=torch.as_tensor(v['idx'],device='cuda',dtype=torch.long)
        def state(name):
            p=torch.as_tensor(v[name],device='cuda')
            return p[:,:3],p[:,3:7],p[:,7:10].exp(),p[:,10].sigmoid(),p[:,11:14]
        full,other=state('before'),state('after')
    m=json.loads((root/'maps/surface/done.json').read_text())
    view=CameraMap(source,root/'maps/background.npz',np.load(base/'K.npy'),groups=m['groups'])
    for x,y in zip(view.p,full,strict=True):assert torch.equal(x[idx],y)
    totals=Counter()
    for k in queries(n)[half::2]:
        mm=load_depth(COR/'indoor_check_1219/reference'/f'{k}.depth',(480,640),'<u2')
        valid,gt,edge=support(mm)
        rgb=load_depth(COR/'indoor_check_1219/reference'/str(k),(480,640,3),'u1')
        def read_image(values):
            if np.isfinite(views[k]).all():
                for x,y in zip(view.p,values,strict=True):x[idx]=y
                color,z=view(views[k])
                depth=z[valid]
            else:color=np.zeros_like(rgb);depth=np.zeros_like(gt)
            assert np.isfinite(depth).all() and depth.min()>=0
            sse=int(np.square(color.astype('i4')-rgb).sum(dtype=np.int64))
            err=np.abs(depth-gt)
            capped=np.where(depth>0,err.clip(max=1.),1.).sum()
            return (err<=.10)&(depth>0),float(capped),sse
        a,u,col=read_image(full)
        b,v,alt=read_image(other)
        row=refs[k]
        assert a.sum()==int(row['ok10']) and len(gt)==int(row['valid']) and col==int(row['sse'])
        assert abs(float(row['capped_m'])-u)<1.e-5
        hit=a&~b
        damage=b&~a
        diff=int(a.sum())-int(b.sum())
        totals.update(dict(views=1,valid=len(gt),correct=int(hit.sum()),damaged=int(damage.sum()),net=diff,
           edge_correct=int((hit&edge).sum()),edge_damaged=int((damage&edge).sum()),gain_m=v-u,
           shared_sse=col,alternative_sse=alt,won=int(diff>0),lost=int(diff<0)))
    publish(OUT,f'swap_{n}_{half}',[dict(totals)])
    print(n,half,dict(totals),flush=True)


def collect():
    allrows=[]
    actions=read(PUB/'operators.csv')
    for n in [1,2,3]:
        x,y=[read(OUT/f'swap_{n}_{j}.csv')[0] for j in (0,1)]
        z={k:sum((float if k=='gain_m' else int)(v[k]) for v in (x,y)) for k in x}
        with np.load(OUT/f'switch_{n}.npz') as v:
            fields=len(v['idx'])
            counts=v['other']
        selected=[r for r in actions if int(r['fold'])==n and r['arm']=='surface'
                  and int(r['action'])>=7 and int(r['size'])>2]
        assert fields==sum(int(r['retained_uids']) for r in selected)
        assert counts.sum()==sum(int(r['retained']) for r in selected)
        assert z['views']==len(queries(n)) and z['net']==z['correct']-z['damaged']
        allrows.append(dict(fold=n,groups=int(counts.sum()),uids=fields,
                      **{f'new_{i}':int(c) for i,c in enumerate(counts)},**z))
    publish(PUB,'swap',allrows)
    print({k:sum(r[k] for r in allrows) for k in allrows[0] if k!='fold'})


if __name__=='__main__':
    torch.set_num_threads(1)
    key=sys.argv[1]
    if key=='collect':collect()
    elif '_' in key:render(*map(int,key.split('_')))
    else:build(int(key))
