"""Common-hit errors and net fixes on identical held RGB-D pixels, after sealing."""
from argparse import ArgumentParser
from pathlib import Path
import numpy as np

from experiments.v3_bench import (arrays,low,observation,pairs,poses,read,save,setup,SeedMap,
                                  Tiled,reference_transform,verify_track)
from experiments.v3_map_projection import bounded_field
from experiments.v3b_transplant import replay_seed

PAIRS=(('seed','geo'),('seed','guard'),('seed','both'),('guard','both'),
       ('pose_geo','geo'),('pose_guard','guard'),('pose_both','both'),('seed','pose_guard'))


def compare(valid,x,y):
    a,b=valid & np.isfinite(x),valid & np.isfinite(y)
    ok=a & (x<=.02)
    new=b & (y<=.02)
    return dict(valid=int(valid.sum()),common=int((a&b).sum()),
                lost=int((a&~b).sum()),added=int((b&~a).sum()),
                before_m=float(x[a&b].sum()),after_m=float(y[a&b].sum()),
                fixed=int((new&~ok).sum()),broken=int((ok&~new).sum()),
                before_ok=int(ok.sum()),after_ok=int(new.sum()))


def run(a):
    setup()
    engine=Tiled('cuda')
    rows=[]
    for scene in a.scenes:
        root=a.tum/('rgbd_dataset_freiburg'+scene)
        seq,_=pairs(root)
        truth=poses(root,[t for t,_,_ in seq])
        fields,expected={},{}
        origin=None
        for name in ('seed','geo','guard','both'):
            path=a.source/scene/name
            cfg,=read(path/'done.csv')
            track=verify_track(seq,read(path/'track.csv'))
            _,T=reference_transform(seq,truth,track)
            if origin is None:
                origin=T
            np.testing.assert_allclose(T,origin,atol=1e-10,rtol=0)
            model=SeedMap.load(path/'map.npz')
            if model.fingerprint!=cfg['sha']:
                raise ValueError('unsealed map')
            fields[name]=arrays(model)
            expected[name]={int(r['index']):r for r in read(path/'eval/queries.csv')
                            if r['clock']=='final' and r['projection']=='bounded'}
            if name!='seed':
                folder=a.transplants/scene/name
                meta,=read(folder/'maps.csv')
                model=replay_seed(root,seq,track,path,cfg,name).model
                if model.fingerprint!=meta['transplanted'] or cfg['sha']!=meta['original']:
                    raise ValueError('unpaired trajectory')
                fields['pose_'+name]=arrays(model)
                expected['pose_'+name]={int(r['index']):r for r in read(folder/'views.csv')
                                         if r['projection']=='bounded'}
        for i in range(39,len(seq),40):
            t=seq[i][0]
            if t not in truth:
                raise ValueError('this paired contrast requires complete fr1 reference')
            q=observation(root,seq[i],origin@truth[t])
            valid=q.depth>0
            errors={}
            data=dict(rgb=np.rint(q.rgb*255).astype('uint8'))
            for name,field in fields.items():
                clipped=bounded_field(field,q.K,q.pose,q.size)
                im=engine(clipped,q.K,q.pose,q.size)[0]
                z=im[...,5]
                hit=valid & np.isfinite(z) & (z>0)
                e=errors[name]=np.where(hit,np.abs(z-q.depth.astype(float)),np.inf)
                r=expected[name][i]
                if (int(r['valid'])!=valid.sum() or int(r['hit'])!=hit.sum()
                        or int(r['ok2'])!=(e<=.02).sum()
                        or not np.isclose(float(r['l1_sum_m']),e[hit].sum(),rtol=1e-10)):
                    raise ValueError((scene,name,i,'score mismatch'))
                if scene=='1_xyz' and name in ('seed','guard','pose_guard'):
                    data[name]=np.rint(255*np.clip(im[...,:3],0,1)).astype('uint8')
                    data[name+'_mask']=np.where(~valid,0,np.where(~hit,1,np.where(e<=.02,2,3))).astype('uint8')
                    data[name+'_cm']=100*e[hit].mean()
            if a.images and scene=='1_xyz':
                a.images.mkdir(parents=True,exist_ok=True)
                np.savez_compressed(a.images/f'{i:04}.npz',**data)
            for before,after in PAIRS:
                rows.append(dict(scene=scene,index=i,before=before,after=after,
                                 **compare(valid,errors[before],errors[after])))
        print(scene,len(rows),flush=True)
    save(a.out,rows)


if __name__=='__main__':
    p=ArgumentParser(description=__doc__)
    p.add_argument('--scenes',nargs='+',default=['1_xyz','1_desk','1_desk2','1_room'])
    p.add_argument('--tum',type=Path,required=True)
    p.add_argument('--source',type=Path,default=Path('work/system'))
    p.add_argument('--transplants',type=Path,default=Path('work/transplant'))
    p.add_argument('--images',type=Path)
    p.add_argument('--out',type=Path,required=True)
    run(p.parse_args())
