"""Keep the actual TTT proposals, predicted precision and witness updates. Swap retention only."""
import os,sys,json
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
import numpy as np
import cv2,torch
from experiments.v3r_board import Packets,view,make,values,observed,prepare,package,ROOT
from experiments.v3r_stream import model,stats,signature
from experiments.v3h_stream_report import read,publish
from experiments.v3h_render import digest
from splatgain.v3p_rays import camera
from splatgain.v3r_policy import compare,panel,fit,choose,accepted,charge

P=Path(__file__).resolve().parents[1]/'results/v3r'
REV={'native':'t','reviewd':'d','reviewm':'m'}


@torch.inference_mode()
def run(n):
    torch.set_num_threads(1)
    cv2.setNumThreads(1)
    root=ROOT/f'paths/{n}'
    base=ROOT/f'maps/{n}'
    data=Packets(root,base)
    with np.load(base/'pairs.npz') as z:sites,sources=z['ids'],z['sources']
    K=np.load(root/'K.npy')
    K[:2,2]-=1
    K[:2]/=4
    models={k:model(k,11) for k in 'tdm'}
    count=len(sites)
    original=base/'maps/ttt'
    old=read(original/'events.csv')
    seal=json.loads((original/'done.json').read_text())
    with np.load(original/'edit.npz') as z:actions,survive,prepose=z['actions'],z['kept'],z['stage']
    assert len(actions)==len(old)==count and data.meta['poses']==seal['poses']
    common=sha256(sites.astype('<i8').tobytes()+sources.astype('<i8').tobytes()).hexdigest()
    assert common==seal['sites']
    full={a:np.empty((data.offsets[-1]+16*count,15),'f') for a in REV if a!='native'}
    offsets={a:[0] for a in full}
    logs={a:[] for a in REV}
    kept={a:[] for a in full}
    def payload(j):
        with np.load(data.folder/f'{j}.npz') as z:
            i,k=map(int,z['witness'])
            assert {i,k}.isdisjoint(z['ids'].tolist()) and i!=k
        b=make(data,j,sites=sites[j],review=True,with_field=True)
        original,ids,slots,alt,x,rev,v,field=b
        w1,w2=view(data,i,K),view(data,k,K)
        p=prepare(field,x,rev,torch.from_numpy(alt[:,:6].copy()),sources[j],x['old'])
        return b,p,w1,w2,panel(field,p,w1,x['old'])
    with ThreadPoolExecutor(2) as pool:
        for t in range(0,count,4):
            for j,(b,p,mid,end,guard) in enumerate(pool.map(payload,range(t,min(t+4,count))),t):
                plan,par=choose(p,'ttt',{'t':compare(p,'t',models['t'][0])})
                stage=fit(p,'ttt',plan,par,guard)
                assert np.array_equal(plan.numpy(),actions[j]) and np.allclose(stage['pose'].numpy(),prepose[j],atol=1.e-7)
                live=values(b,stage)
                obs=.5*(observed(b,stage,live,camera(mid,stage['delta']))+observed(b,stage,live,end))
                net=obs[:,0]-obs[:,1]
                for a,key in REV.items():
                    keep=accepted(p,'ttt',models[key][0],plan,obs)
                    assert charge(keep)==48 and ((keep<0)|(keep==plan)).all()
                    if a=='native':
                        assert np.array_equal(keep.numpy(),survive[j])
                        row={k:float(v) for k,v in old[j].items()}
                        assert int(((net<-.0001)&(keep>=0)).sum())==row['negative_kept']
                    else:
                        out=fit(p,'ttt',keep,par,guard)
                        q=values(b,out)
                        row=stats('ttt',plan,keep,stage,out,obs,False)
                        lo=offsets[a][-1]
                        hi=lo+len(q)
                        full[a][lo:hi]=q
                        offsets[a].append(hi)
                        kept[a].append(keep.numpy().astype('i1'))
                    row.update(offered_negative=int(((plan>=0)&(net<-.0001)).sum()),
                        selected=int((keep>=0).sum()),replaced=int(((keep>=0)&torch.from_numpy(survive[j]<0)).sum()),
                        value=float(net[keep>=0].sum()),cost=int(charge(keep)))
                    logs[a].append(row)
            if not t%120:print(n,t,count,flush=True)
    rows=[]
    for a in REV:
        sums={k:sum(r[k] for r in logs[a]) for k in logs[a][0]}
        assert sums['retained']==sums['cost']==count*48
        assert sums['writes']==count*64
        info=dict(fold=n,inputs=data.meta['inputs'],poses=data.meta['poses'],sites=common,
                  operator=signature(models,'ttt'),review=models[REV[a]][1] or 'direct',blocks=count,
                  selected_from=digest(original/'edit.npz'),**sums)
        if a!='native':
            d=base/'maps'/a
            d.mkdir(exist_ok=True)
            publish(d,'events',logs[a])
            np.savez_compressed(d/'retention.npz',kept=kept[a])
            package(d,full[a][:offsets[a][-1]],offsets[a],data.cams,info,a)
        rows.append(dict(arm=a,**info))
    assert len(set(r['offered_negative'] for r in rows))==1
    publish(base,'reviews',rows)


def collect():
    from experiments.v3r_corridor import pool
    full=[]
    outcomes=[]
    clock={}
    for a in REV:
        arm=a if a!='native' else 'ttt'
        full+=pool('P1',arm,'X1',clock=clock)
        for n in (1,2,3):
            d=ROOT/f'maps/{n}'
            info,=[r for r in read(d/'reviews.csv') if r['arm']==a]
            r,=read(ROOT/f'score/{n}/P1/{arm}/X1/summary.csv')
            assert info['selected_from']==digest(d/'maps/ttt/edit.npz') and r['model']==digest(d/f'maps/{arm}/field.npz')
            outcomes.append(dict(**info,map_sha=r['model']))
    publish(P,'review',full)
    publish(P,'review_budget',outcomes)


if __name__=='__main__':
    if sys.argv[1]=='collect':collect()
    else:run(int(sys.argv[1]))
