"""Strict retained-only pose graph and map-camera revision, with no reference image read."""
from pathlib import Path
import os,sys,json
from functools import lru_cache
from hashlib import sha256
from copy import deepcopy
from lz4.frame import decompress
import cv2,numpy as np
from scipy.spatial.transform import Rotation
from experiments.v3j_protocol import verify,keep,lap,LAPS,digest
from experiments.v3k_graph import Lap,build
from experiments.v3k_register import samples,refine,alignment
from experiments.v3q_loop import LINK
from experiments.v3h_stream_report import publish,read
from splatgain.v3i_fusion import pose_cost
from splatgain.v3r_graph import correct
COR=Path(os.environ['COR'])
OLD=COR/'sg-v3k'
ROOT=COR/'paths'
PUB=Path('results/v3r')


def surface(base,n,old,rows,*,exclude=()):
    keys=keep(n)
    K=np.load(base/'K.npy')
    bank={int(r['id']):r['sha'] for r in rows}
    @lru_cache(maxsize=120)
    def sensor(i):
        assert i in bank and lap(i)!=n
        b=decompress((base/'frames'/str(i)).read_bytes())
        assert sha256(b).hexdigest()==bank[i]
        mm=np.frombuffer(b,'<u2',offset=921600).reshape(480,640)
        return samples(mm.astype('f')*.001,K)
    cams=old[1::3]
    ids=np.asarray(keys)[1::3]
    owner=np.array([lap(i) for i in ids])
    eligible=np.ones(len(ids),bool)
    if len(exclude):eligible=(abs(ids[:,None]-np.asarray(exclude).reshape(1,-1))>27).all(1)
    rel=[]
    probe=[]
    for j,i in enumerate(ids):
        if not eligible[j]:continue
        T=cams[j]
        other=np.flatnonzero((owner!=owner[j])&eligible)
        use=other[np.argsort(pose_cost(cams[other],T),kind='stable')[:4]]
        worlds=[(cams[k],sensor(ids[k])) for k in use]
        S,ok,dist=refine(T,sensor(i),worlds,K)
        # Check on the two neighbouring non-query views, neither used by this fit.
        gains=[]
        for pos in [3*j,3*j+2]:
            U=old[pos]
            xyz,_,valid,check=sensor(keys[pos])
            q=xyz[valid&check]
            if len(q)<50:continue
            cost=alignment(q,U,worlds,K,.4)
            R=S@np.linalg.solve(T,U)
            gains.append(cost-alignment(q,R,worlds,K,.4))
        accept=ok and len(gains)==2 and np.mean(gains)>.00025 and min(gains)>-.0005
        if accept:
            d=np.r_[S[:3,3]-T[:3,3],Rotation.from_matrix(S[:3,:3]@T[:3,:3].T).as_rotvec()]
            rel.append((j,use[0],d))
        probe.append(dict(index=j,proposed=int(ok),retained=int(accept),dist_m=dist,
                  source_frame=int(i),other_frame=int(ids[use[0]]),gain_mm=1000*np.mean(gains) if gains else 0.))
        if j%120==0:print(n,j,len(rel),flush=True)
    revised,x=correct(cams,owner,rel)
    # Anchor's own triplet preserves its internal extrinsics and keeps immutable row identities.
    T=revised@np.linalg.inv(cams)
    new=(T[:,None]@old.reshape(-1,3,4,4)).reshape(-1,4,4)
    new[:3]=old[:3]
    assert np.allclose(new[1::3],revised,atol=1.e-8) and np.isfinite(new).all()
    assert np.allclose(np.linalg.det(new[:,:3,:3]),1.,atol=1.e-6)
    assert set(map(int,bank))==set(keys)
    return new,x,probe,rel


def run(n):
    cv2.setNumThreads(1)
    base=OLD/f'center/splits/{n}'
    dest=ROOT/str(n)
    dest.mkdir(exist_ok=True)
    meta,rows=verify(base)
    K=np.load(base/'K.npy')
    keys=keep(n)
    assert n==meta['fold'] and all(lap(i)!=n and i%8!=4 for i in keys)
    a,b=[Lap(OLD/'odom',base/'frames',K,k) for k in LAPS if k!=n]
    open_map,first=build(a,b,OLD/'odom',LINK,False)
    tracked,info=build(a,b,OLD/'odom',LINK,True)
    with np.load(base/'track.npz') as z:
        assert np.array_equal(z['ids'],keys)
        old=z['poses']
    discrepancy=np.max(abs(np.stack([tracked[i] for i in keys])-old))
    assert discrepancy<1.e-6,discrepancy
    new,x,probe,rel=surface(base,n,old,rows)
    cams=old[1::3]
    ids=np.asarray(keys)[1::3]
    for key in ('list.csv','K.npy','frames'):
        p=dest/key
        if not p.exists():p.symlink_to(base/key)
        assert p.samefile(base/key)
    if not (dest/'prior.npz').exists():(dest/'prior.npz').symlink_to(base/'track.npz')
    np.savez(dest/'track.npz',ids=keys,poses=new)
    result=dict(meta,prior=meta['poses'],poses=digest(dest/'track.npz'))
    assert result['prior']!=result['poses']
    (dest/'sealed.json').write_text(json.dumps(result))
    verify(dest)
    publish(dest,'witness',probe)
    np.savez(dest/'correction.npz',delta=x,ids=ids)
    shift=np.linalg.norm(x[:,:3],axis=1)
    turn=np.degrees(np.linalg.norm(x[:,3:],axis=1))
    def defect(after):
        return np.median([np.linalg.norm(x[i,:3]-x[j,:3]+np.cross(cams[i,:3,3]-cams[j,:3,3],x[j,3:])-d[:3])
                          if after else np.linalg.norm(d[:3]) for i,j,d in rel])
    metrics=dict(fold=n,writes=len(keys),anchors=len(ids),original=meta['poses'],corrected=result['poses'],inputs=meta['inputs'],
        replay_max=discrepancy,links=info['links'],seam_support=info['support'],seam_m=info['seam_m'],
        graph_before_m=first['median_m'],graph_after_m=info['median_m'],proposed=sum(r['proposed'] for r in probe),
        accepted=len(rel),changed=int((shift>1.e-6).sum()),mean_mm=1000*shift.mean(),p90_mm=1000*np.percentile(shift,90),
        max_mm=1000*shift.max(),mean_degrees=turn.mean(),factor_before_m=defect(False),factor_after_m=defect(True))
    publish(dest,'revision',[metrics])
    print('sealed',metrics,flush=True)


if __name__=='__main__':
    if sys.argv[1]=='collect':
        q=[read(ROOT/f'{n}/revision.csv')[0] for n in LAPS]
        assert sum(int(r['writes']) for r in q)==6948
        publish(PUB,'revision',q)
    else:run(int(sys.argv[1]))
