"""Fixed two-lap sources. Solve a shared witness pose, old rows and added children for every block."""
from pathlib import Path
from hashlib import sha256
import os,sys,tempfile
from concurrent.futures import ThreadPoolExecutor
from lz4.frame import decompress
import numpy as np
import torch,cv2
from experiments.v3m_board import Packets,make,write,package,publish,LIMIT,admit
from experiments.v3p_stream import model,key,policy,settle,stats,NOSPLIT,FREEZE,CROSS
from experiments.v3p_act import field_effect
from experiments.v3h_learn_pair_render import image as full_image
from splatgain.v3_learn import raster
from splatgain.v3_learn_data import visibility,project
from splatgain.real.sequence import Frame
from splatgain.v3p_solve import realize
from splatgain.v3p_rays import camera,prepare,BIRTH

ARMS=('direct','coupled','mlp','freeze','mlpfix','directfix','old','mlpold','directold',
      'blind','static','local','short','noexchange','shared','sharedmlp')
LIMITED=('coupled','mlp','direct','freeze')
ROOT=Path(os.environ['COR'])


def view(data,k,K):
    buf=decompress((data.root/'frames'/str(k)).read_bytes())
    assert sha256(buf).hexdigest()==data.hashes[k]
    rgb=np.frombuffer(buf,'u1',count=921600).reshape(480,640,3)[1::4,1::4].astype('f')/255.
    depth=np.frombuffer(buf,'<u2',offset=921600).reshape(480,640)[1::4,1::4].astype('f')*.001
    return Frame(str(k),k/30.,K,data.poses[k],rgb,depth)


def values(block,edit):
    pts,ids,slots,alt=block[:4]
    state=write(pts,ids,slots,alt,dict(act=edit['use'].long(),points=edit['points'],revoke=edit['revoke']),allow_skip=True)
    code=edit['revoke'].numpy()
    assert np.array_equal(state[ids,14],pts[ids,14]-code)
    assert np.array_equal(state[ids[~edit['use'].numpy()]],pts[ids[~edit['use'].numpy()]])
    src=edit['parents'].numpy()
    if len(src):
        child=pts[src].copy()
        rows=edit['children'].numpy()
        child[:,:3]=rows[:,:3]
        child[:,7:14]=rows[:,12:19]
        child[:,14]=1.
        state=np.concatenate([state,child])
    return state


def image(p,fr,xy,v):
    try:
        return full_image(p,fr,xy,v)
    except ValueError as exc:
        if str(exc)!='too few projected centers':raise
    # All available neighbours instead of repeating a missing neighbour. The full evaluator is unchanged.
    uv,z=project(p,fr)
    h,w=fr.size
    ids=np.flatnonzero((z>.05)&(uv[:,0]>-8)&(uv[:,0]<w+8)&(uv[:,1]>-8)&(uv[:,1]<h+8))
    k=len(ids)
    assert k<16
    if not k:return p.new_zeros(len(xy),4,5)
    ids=ids[np.lexsort((ids,z[ids]))]
    arr=p[ids].repeat(len(xy),1)
    a=raster(arr,dict(v,uv=v['uv'].repeat_interleave(k,0))).reshape(len(xy),k,4,5)
    return a[:,0]+(a[:,1:]*torch.cumprod(1.-a[:,:-1,:,4:],1)).sum(1)


def observed(block,trial,live,fr):
    p=block[-1]
    ids=block[1]
    q=p.clone()
    q[ids,:3]=torch.from_numpy(live[ids,:3])
    q[ids,12:]=torch.from_numpy(live[ids,7:14])
    q=torch.cat([q,trial['children']])
    xy=project(p,fr)[0][ids]
    v=visibility(p,ids,fr)
    return field_effect(v,image(p,fr,xy,v),image(q,fr,xy,v))


@torch.no_grad()
def build(n,methods=ARMS,bounded=LIMITED,filename='decisions',loader=model,lookup=key,adaptive=None):
    torch.set_num_threads(1);cv2.setNumThreads(1)
    root=ROOT/f'sg-v3k/center/splits/{n}'
    base=ROOT/f'maps/{n}'
    limit=ROOT/f'limit/{n}/maps'
    data=Packets(root,base)
    with np.load(Path(os.environ['PRIOR'])/f'corridor/maps/{n}/pairs.npz') as z:
        sites,sources=z['ids'],z['sources']
    K=np.load(root/'K.npy')
    K[:2,2]-=1;K[:2]/=4
    with np.load(limit/'background.npz') as z:extra=len(z['center'])
    models={k:loader(k,11 if k!='direct' else 0) for k in dict.fromkeys(lookup(a) for a in methods)}
    count=len(sites)
    offsets={a:data.offsets+np.arange(count+1)*(0 if a in NOSPLIT else 6) for a in methods}
    if adaptive is not None:
        assert not bounded
        offsets={a:np.zeros(count+1,dtype='i8') for a in methods}
    # File-backed arrays keep the full variants evictable, including on worker interruption.
    files=[]
    def slab(count):
        h=tempfile.TemporaryFile(dir=os.environ['TMPDIR'])
        files.append(h)
        return np.memmap(h,mode='w+',dtype='f',shape=(int(count),15))
    final={a:slab(offsets[a][-1] if adaptive is None else data.offsets[-1]+16*count) for a in methods}
    small={a:slab(LIMIT) for a in bounded}
    log={a:[] for a in methods}
    trace={a:[] for a in methods}
    admitted=[0]
    id_hash=sha256()
    source_hash=sha256(sites.astype('<i8').tobytes()+sources.astype('<i8').tobytes()).hexdigest()
    def payload(j):
        with np.load(data.folder/f'{j}.npz') as z:
            w1,w2=map(int,z['witness'])
            assert {w1,w2}.isdisjoint(z['ids'].tolist()) and w1!=w2
            retained=admit(z['grid'],sites[j])
        block=make(data,j,sites=sites[j],review=True,with_field=True)
        old,ids,slots,alt,x,rev,v,allp=block
        prior=torch.from_numpy(alt[:,:6].copy())
        a=view(data,w1,K)
        b=view(data,w2,K)
        assert torch.allclose(x['old']['T'],torch.tensor(a.pose).float())
        p=prepare(allp,x,rev,prior,sources[j],x['old'])
        return block,p,retained,a,b
    with ThreadPoolExecutor(2) as pool:
        for first in range(0,count,4):
            for j,(block,p,common,w1,w2) in enumerate(pool.map(payload,range(first,min(first+4,count))),first):
                lo=admitted[-1];hi=lo+len(common)+6
                assert hi+extra<=LIMIT and np.isin(block[1],common).all()
                admitted.append(hi)
                id_hash.update(common.astype('<i8').tobytes())
                donor=None
                if adaptive is not None:test=adaptive.held(block[-1],p,w1)
                for a in methods:
                    net=models[lookup(a)][0]
                    if adaptive is None:
                        plan,par=policy(p,net,a)
                        x,y=donor if a in CROSS else (None,None)
                        trial=realize(p,plan,par,a in FREEZE,x)
                    else:
                        plan,par=adaptive.action(p,a,net)
                        trial=adaptive.fit(p,a,plan,par,test)
                    live=values(block,trial)
                    obs=(observed(block,trial,live,camera(w1,trial['delta']))+observed(block,trial,live,w2))*.5
                    if adaptive is None:
                        keep,_=settle(p,net,a,plan,obs)
                        edit=realize(p,keep,par,a in FREEZE,y)
                    else:
                        keep=adaptive.accepted(p,a,net,plan,obs)
                        edit=adaptive.fit(p,a,keep,par,test)
                    if a=='direct':donor=(trial['pose'],edit['pose'])
                    state=values(block,edit)
                    rec=stats(plan,keep,trial,edit,obs,False)
                    assert len(state)==len(block[0])+rec['new']
                    if adaptive is not None:offsets[a][j+1]=offsets[a][j]+len(state)
                    low,high=offsets[a][j:j+2]
                    final[a][low:high]=state
                    if a in bounded:
                        small[a][lo:hi-6]=state[common]
                        small[a][hi-6:hi]=state[-6:]
                        small[a][lo:hi,7:9]+=.5*np.log(len(state)/(hi-lo))
                    log[a].append(rec)
                    parents=edit['parents'].numpy()
                    if adaptive is not None:parents=np.pad(parents,(0,16-len(parents)),constant_values=-1)
                    trace[a].append((plan.numpy().astype('i1'),keep.numpy().astype('i1'),parents,
                                      edit['pose'].numpy(),trial['pose'].numpy(),np.where(edit['revoke'].numpy(),block[2],-1)))
            if first%40==0:print(n,first,count,flush=True)
    rows=[]
    for a in methods:
        d=base/'maps'/a
        d.mkdir(exist_ok=True)
        plan,keep,parent,pose,pre,undo=map(np.stack,zip(*trace[a],strict=True))
        assert int((undo>=0).sum())==sum(z['source_undo'] for z in log[a])
        if a in CROSS:assert np.array_equal(pose,np.stack([q[3] for q in trace['direct']]))
        np.savez_compressed(d/'edit.npz',actions=plan,kept=keep,parents=parent,pose=pose,stage=pre,undo=undo)
        info=dict(fold=n,inputs=data.meta['inputs'],poses=data.meta['poses'],sites=source_hash,
                  model=models[lookup(a)][1],blocks=count,**{k:sum(r[k] for r in log[a]) for k in log[a][0]})
        package(d,final[a][:offsets[a][-1]],offsets[a],data.cams,info,a)
        if a in bounded:
            tag='limit_'+a
            package(limit/tag,small[a][:admitted[-1]],admitted,data.cams,
                     dict(**info,ids=id_hash.hexdigest(),extra_points=extra,limit=LIMIT),tag)
        rows.append(dict(arm=a,**info))
    publish(base,filename,rows)
    for h in files:h.close()


if __name__=='__main__':build(int(sys.argv[1]))
