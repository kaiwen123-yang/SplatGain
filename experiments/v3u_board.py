"""Shared corridor candidates. Preserve map anchors while fitting the local witness-camera increment."""
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
import os,sys,tempfile
import cv2,numpy as np,torch
from experiments.v3p_board import Packets,view,make,values,observed,prepare,package,admit,LIMIT,ROOT
from experiments.v3u_stream import stats,decide,load,DATA,NAMES as CANDIDATES,weight
from experiments.v3h_stream_report import publish
from splatgain.v3p_rays import camera
from splatgain.v3r_policy import panel,fit,charge
from splatgain.v3u_local import proposals,review
NAMES=('anchor','joint','pool','isolated','blind','no_undo','single','noregret')
LIMITED=NAMES
OUT=DATA.parent/'boards'


@torch.inference_mode()
def build(n,arms=NAMES,limited=LIMITED):
    torch.set_num_threads(1)
    cv2.setNumThreads(1)
    root=ROOT/f'paths/{n}'
    base=ROOT/f'maps/{n}'
    limit=ROOT/f'limit/{n}/maps'
    dest=OUT/str(n)
    dest.mkdir(parents=True,exist_ok=True)
    # v3r retired the derived per-anchor arrays. Reconstruct them in our own workspace.
    work=dest/'input'
    work.mkdir(exist_ok=True)
    if not (work/'pack').exists():(work/'pack').symlink_to(base/'pack')
    assert (work/'pack').samefile(base/'pack')
    if not (work/'ledger/sealed.json').exists():
        from experiments.v3i_build import run
        run(root,root/'frames',root/'prior.npz',root/'track.npz',work/'ledger',1,fold=n)
    for key in ('ledger.csv','sealed.json'):
        assert (base/'ledger'/key).read_bytes()==(work/'ledger'/key).read_bytes()
    data=Packets(root,work)
    with np.load(base/'pairs.npz') as z:sites,sources=z['ids'],z['sources']
    K=np.load(root/'K.npy')
    K[:2,2]-=1
    K[:2]/=4
    if limited:
        with np.load(limit/'background.npz') as z:extra=len(z['center'])
    torch.cuda.set_per_process_memory_fraction(.10)
    models={a:(load(a,11) if a!='anchor' else None) for a in arms}
    hashes={a:weight(a,11) for a in arms}
    control=np.load(base/'maps/ddd/edit.npz')
    expected={k:control[k] for k in ('actions','kept','pose','parents')}
    control.close()
    count=len(sites)
    handles=[]
    def reserve(size):
        h=tempfile.TemporaryFile(dir=os.environ['TMPDIR'])
        handles.append(h)
        return np.memmap(h,mode='w+',dtype='f',shape=(int(size),15))
    full={a:reserve(data.offsets[-1]+16*count) for a in arms}
    small={a:reserve(LIMIT) for a in limited}
    offsets={a:[0] for a in arms}
    kept={a:[0] for a in limited}
    logs={a:[] for a in arms}
    traces={a:[] for a in arms}
    common_ids=sha256()
    digest=sha256(sites.astype('<i8').tobytes()+sources.astype('<i8').tobytes()).hexdigest()
    def payload(j):
        with np.load(data.folder/f'{j}.npz') as z:
            i,k=map(int,z['witness'])
            assert {i,k}.isdisjoint(z['ids'].tolist()) and i!=k
            keep=admit(z['grid'],sites[j])
        b=make(data,j,sites=sites[j],review=True,with_field=True)
        original,ids,slots,alt,x,rev,v,field=b
        w1,w2=view(data,i,K),view(data,k,K)
        assert torch.allclose(x['old']['T'],torch.as_tensor(w1.pose).float())
        p=prepare(field,x,rev,torch.from_numpy(alt[:,:6].copy()),sources[j],x['old'])
        return b,p,keep,view(data,int(data.ids[j]),K),w1,w2,panel(field,p,w1,x['old'])
    with ThreadPoolExecutor(1) as pool:
        for t in range(0,count,4):
            for j,(b,p,common,now,mid,end,guard) in enumerate(pool.map(payload,range(t,min(t+4,count))),t):
                assert np.isin(b[1],common).all()
                common_ids.update(common.astype('<i8').tobytes())
                args=proposals(p,now,mid,p.x['old'],guard)
                for a in arms:
                    plan,par,idx,margin,exposed,changed,base_plan,links=decide(p,models[a],now,mid,p.x['old'],guard,a,shared=args)
                    stage=fit(p,'ddd',plan,par,guard)
                    live=values(b,stage)
                    if charge(plan):
                        obs=.5*(observed(b,stage,live,camera(mid,stage['delta']))+observed(b,stage,live,end))
                    else:obs=torch.zeros(102,2)
                    keep,audit=review(p,guard,plan,base_plan,stage,obs,enabled=a!='no_undo')
                    out=fit(p,'ddd',keep,par,guard)
                    field=values(b,out)
                    row=stats(a,plan,keep,stage,out,obs,False)
                    row.update(exposed=exposed,changed=changed,overlap=links,**audit)
                    row.update({f'select_{k}':int(k==CANDIDATES[idx]) for k in CANDIDATES})
                    if a=='anchor':
                        assert np.array_equal(plan.numpy(),expected['actions'][j])
                        assert np.array_equal(keep.numpy(),expected['kept'][j])
                        assert np.allclose(out['pose'].numpy(),expected['pose'][j],atol=1.e-6)
                    m=len(out['children'])
                    assert len(field)==len(b[0])+m and m<=16
                    lo=offsets[a][-1]
                    hi=lo+len(field)
                    full[a][lo:hi]=field
                    offsets[a].append(hi)
                    if a in limited:
                        start=kept[a][-1]
                        stop=start+len(common)+m
                        assert stop+extra<=LIMIT
                        small[a][start:start+len(common)]=field[common]
                        if m:small[a][stop-m:stop]=field[-m:]
                        small[a][start:stop,7:9]+=.5*np.log(len(field)/(stop-start))
                        kept[a].append(stop)
                    logs[a].append(row)
                    parents=np.pad(out['parents'].numpy(),(0,16-m),constant_values=-1)
                    traces[a].append((plan.numpy().astype('i1'),keep.numpy().astype('i1'),parents,
                                      out['pose'].numpy(),stage['pose'].numpy(),np.where(out['revoke'].numpy(),b[2],-1)))
            if t%40==0:print(n,t,count,flush=True)
    receipts=[]
    for a in arms:
        d=dest/a
        d.mkdir(exist_ok=True)
        x,y,parents,pos,pre,undo=map(np.stack,zip(*traces[a],strict=True))
        assert np.all((parents>=0).sum(1)==(y>=4).sum(1))
        assert int((undo>=0).sum())==sum(r['restored'] for r in logs[a])
        np.savez_compressed(d/'edit.npz',actions=x,kept=y,parents=parents,pose=pos,stage=pre,undo=undo)
        publish(d,'events',logs[a])
        info=dict(fold=n,inputs=data.meta['inputs'],poses=data.meta['poses'],sites=digest,
                   model=hashes[a],blocks=count,**{k:sum(r[k] for r in logs[a]) for k in logs[a][0]})
        if a=='anchor':
            assert np.array_equal(parents,expected['parents'])
            receipts.append(dict(arm=a,**info))
            continue
        package(d,full[a][:offsets[a][-1]],offsets[a],data.cams,info,a)
        if a in limited:
            tag='limit_'+a
            package(dest/tag,small[a][:kept[a][-1]],kept[a],data.cams,
                    dict(**info,ids=common_ids.hexdigest(),extra_points=extra,limit=LIMIT),tag)
        receipts.append(dict(arm=a,**info))
    publish(dest,'decisions',receipts)
    for h in handles:h.close()


if __name__=='__main__':build(int(sys.argv[1]))
