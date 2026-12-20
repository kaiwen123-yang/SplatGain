"""Stress test temporal proximity. Drop entire dependent blocks, never just their colour."""
from argparse import ArgumentParser
from pathlib import Path
import cv2
import numpy as np

from experiments.v3h_birth import one,report
from experiments.v3e_paired import save,support
from experiments.v3e_measure import read,FRAMES,SECTIONS
from experiments.v3h_render import scene,decode
from experiments.v3i_render import combine
from splatgain.v3i_fusion import pose_cost


def eligibility(keys,dependencies,i,gap):
    return (abs(keys-i)>gap)&(np.abs(dependencies-i)>gap).all(1)


def lap_masks(keys,dependencies,lo,hi,seed=11):
    """Remove whole groups touched by the target lap. Keep poses and associations fixed."""
    if hi<=lo or len(dependencies)!=len(keys):
        raise ValueError('bad lap bounds or dependencies')
    touches=(keys>=lo)&(keys<hi)
    touches|=((dependencies>=lo)&(dependencies<hi)).any(1)
    keep=~touches
    random=np.zeros(len(keys),dtype=bool)
    random[np.random.default_rng(seed).permutation(len(keys))[:keep.sum()]]=True
    return dict(all=np.ones_like(keep),exclude_lap=keep,random_groups=random)


def refold_block(table,lo,hi):
    """Keep the footprint of a non-target anchor, revoke all votes from a selected interval."""
    from splatgain.v3i_fusion import SourceState
    rejected=(table.ids>=lo)&(table.ids<hi)
    if rejected[0] or hi<=lo:
        raise ValueError('cannot keep the target anchor footprint')
    state=SourceState(table)
    before=state.read()
    receipts=[]
    for j in np.flatnonzero(rejected):
        targets=np.flatnonzero(state.active[j])
        if len(targets):
            receipts.append(state.withdraw(table.ids[j],targets,generation=state.generation))
    if state.active[rejected].any():
        raise ValueError('source leakage')
    result,count,_=state.read()
    removed=int((before[1]-count).sum())
    if removed!=np.count_nonzero(table.weight[rejected]) or (count<1).any():
        raise ValueError('lost distinct support')
    for receipt in reversed(receipts):
        state.restore(receipt)
    if any(not np.array_equal(x,y) for x,y in zip(before,state.read(),strict=True)):
        raise ValueError('failed exact restoration')
    return result,removed


def refold_map(root,keys,deps,lo,hi,offsets,cams,field):
    from concurrent.futures import ThreadPoolExecutor
    from splatgain.v3i_fusion import Ledger,world
    from experiments.v3h_render import scene
    import torch
    keep=(keys<lo)|(keys>=hi)
    complete=keep&~((deps>=lo)&(deps<hi)).any(1)
    affected=np.flatnonzero(keep&~complete)
    def part(j):
        with np.load(root/'ledger'/f'{keys[j]}.npz') as data:
            table=Ledger(*(data[key] for key in ('ids','pixels','values','weight')))
            if table.ids[0]!=keys[j] or not np.array_equal(data['T'],cams[j]):
                raise ValueError('wrong source anchors')
        patch,n=refold_block(table,lo,hi)
        patch[:,:3]=world(patch[:,:3],cams[j])
        return patch,n
    xyz,rgb=field[0].clone(),field[4].clone()
    total=0
    with ThreadPoolExecutor(4) as pool:
        for j,(patch,n) in zip(affected,pool.map(part,affected),strict=True):
            a,b=offsets[j:j+2]
            value=torch.as_tensor(patch,device='cuda')
            xyz[a:b]=value[:,:3]
            rgb[a:b]=value[:,3:]
            total+=n
    anchor_path=root/'maps/single/field.npz'
    with np.load(anchor_path) as src:
        if not np.array_equal(src['offsets'],offsets) or not np.array_equal(src['anchors'],cams):
            raise ValueError('inconsistent anchor layout')
    single=scene(anchor_path)[:5]
    fields=dict(all=field,whole_groups=field,source_refold=(xyz,*field[1:4],rgb),anchors_only=single)
    masks=dict(all=np.ones_like(keep),whole_groups=complete,source_refold=keep,anchors_only=keep)
    return fields,masks,total


def run(root,views,Kfile,ref,rendered,out,exclude_lap=False,refold=False):
    import gsplat
    import torch
    torch.set_num_threads(1)
    cv2.setNumThreads(1)
    if refold and not exclude_lap:
        raise ValueError('use --refold with --exclude-lap')
    field=root/('maps/fused/field.npz' if refold else 'maps/evidence/field.npz')
    background=root/'maps/background.npz'
    X=np.load(views)
    keys=np.arange(3,10204,8)
    deps=np.full((len(keys),8),-50000,dtype=int)
    for j,i in enumerate(keys):
        with np.load(root/'ledger'/f'{i}.npz') as file:
            sources=file['ids']
        deps[j,:len(sources)]=sources
        if not refold and i+5<10204:
            deps[j,-1]=i+5
    if (deps%8==4).any():
        raise ValueError('query used')
    with np.load(field) as z,np.load(background) as y:
        offsets=z['offsets']
        cams=z['anchors']
        bg=y['offsets']
        if not np.array_equal(cams,y['anchors']):
            raise ValueError('wrong colour layer')
    P=scene(field)[:5]
    B=scene(background)[:5]
    uid=torch.as_tensor(np.repeat(np.arange(len(cams),dtype='i4'),np.diff(offsets)),device='cuda')
    K=torch.as_tensor(np.load(Kfile),device='cuda',dtype=torch.float32)[None]
    K[:,:2,2]+=.5
    def draw(p,V,bgval=.05):
        im,alpha,_=gsplat.rasterization(*p,V,K,640,480,near_plane=.05,eps2d=.09,packed=False,
                                       render_mode='RGB+ED',backgrounds=K.new_full((1,3),bgval))
        return im,alpha
    def render(k,allowed,P=P):
        if not np.isfinite(X[k]).all():
            return np.zeros((480,640,3),'u1'),np.zeros((480,640),'f')
        order=np.argsort(np.where(allowed,pose_cost(cams,X[k]),np.inf),kind='stable')
        if allowed.sum()<81 or not allowed[order[:81]].all():
            raise ValueError('too few eligible groups')
        V=torch.as_tensor(np.linalg.inv(X[k]),device='cuda',dtype=torch.float32)[None]
        # Zero all excluded opacities in the global fallback as well.
        O=P[3]*torch.as_tensor(allowed,device='cuda')[uid]
        mixed=draw([*P[:3],O,P[4]],V)
        for left,right in ((27,81),(9,27),(3,9),(1,3),(0,1)):
            band=order[left:right]
            subset=[torch.cat([v[offsets[t]:offsets[t+1]] for t in band]) for v in P]
            part=draw(subset,V)
            mixed=combine(*mixed,*part)
        im,alpha=mixed
        i=order[0]
        c=(im[...,:3]*255).clamp(0,255).byte().float()/255.
        if bg[i+1]>bg[i]:
            extra,beta=draw([v[bg[i]:bg[i+1]] for v in B],V,0.)
            premult=part[0][...,:3]-.05*(1.-part[1])
            c=c+beta*(premult-c)+(1.-part[1])*extra[...,:3]
        return (c[0].clamp(0.,1.)*255).round().byte().cpu().numpy(),torch.where(
            alpha[0,:,:,0]>=.5,im[0,:,:,3],0.).cpu().numpy()
    if exclude_lap:
        rows=[]
        with torch.inference_mode():
            for label,lo,hi in SECTIONS[2:5]:
                masks=lap_masks(keys,deps,lo,hi)
                fields={m:P for m in masks}
                if refold:
                    fields,masks,n=refold_map(root,keys,deps,lo,hi,offsets,cams,P)
                totals={m:np.zeros(12) for m in masks}
                for k in FRAMES[::4]:
                    if not lo<=k<hi:
                        continue
                    truth=read(ref/str(k),(480,640,3),'u1')
                    ctx=support(read(ref/f'{k}.depth',(480,640),'<u2'))
                    for m,allowed in masks.items():
                        rgb,z=render(k,allowed,fields[m])
                        totals[m]+=one(ctx,truth,rgb,z)
                for m,allowed in masks.items():
                    points=int(np.diff(offsets)[allowed].sum())
                    row=report('evidence_rgb',label,m,points,totals[m])
                    row.update(groups=int(allowed.sum()),extra_rgb=int(np.diff(bg)[allowed].sum()))
                    if refold:
                        row.update(arm='analytic_rgb',revoked=n if m=='source_refold' else 0)
                    rows.append(row)
                    print(label,m,row['views'],row['groups'],row['mae_cm'],row['ok10_pct'],flush=True)
        save(out,rows)
        return
    sums={g:np.zeros(12) for g in (0,8,32)}
    with torch.inference_mode():
        for n,k in enumerate(FRAMES[::4]):
            images={0:decode(rendered,k),**{g:render(k,eligibility(keys,deps,k,g)) for g in (8,32)}}
            truth=read(ref/str(k),(480,640,3),'u1')
            ctx=support(read(ref/f'{k}.depth',(480,640),'<u2'))
            for g,(rgb,z) in images.items():
                sums[g]+=one(ctx,truth,rgb,z)
            if not n%50:
                print('stress',n,flush=True)
    rows=[report('evidence_rgb','sampled',str(g),len(uid),v) for g,v in sums.items()]
    save(out,rows)
    print(rows,flush=True)


if __name__=='__main__':
    p=ArgumentParser(description=__doc__)
    for k in ('root','views','Kfile','ref','rendered','out'):
        p.add_argument(k,type=Path)
    p.add_argument('--exclude-lap',action='store_true',help='rerender all, lap-removed and matched group counts')
    p.add_argument('--refold',action='store_true',help='compare surgical source withdrawal on analytic maps')
    run(**vars(p.parse_args()))
