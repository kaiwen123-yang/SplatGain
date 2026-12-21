"""Independent revisit localization. Exclude held images, keep missing query positions immutable."""
from pathlib import Path
from functools import lru_cache
from hashlib import sha256
import os,sys
import numpy as np
import cv2
from lz4.frame import decompress
from experiments.v3q_loop import ROOT,LINK,OUT
from experiments.v3k_graph import Lap,localize
from experiments.v3j_protocol import LAPS,queries,lap
from experiments.v3k_register import samples,alignment,refine
from experiments.v3h_stream_report import read,publish
from experiments.v3h_render import digest
from splatgain.v3i_fusion import pose_cost


def run(n):
    cv2.setNumThreads(1)
    folders=ROOT.parent/'paths'
    other=folders/str(next(i for i in LAPS if i!=n))
    folder=folders/str(n)
    K=np.load(folder/'K.npy')
    assert np.array_equal(K,np.load(other/'K.npy'))
    expected={int(v['id']):v['sha'] for v in read(folder/'list.csv')}
    held={int(v['id']):v['sha'] for v in read(other/'list.csv') if lap(int(v['id']))==n}
    assert not set(expected)&set(held)
    with np.load(folder/'track.npz') as z:source=dict(zip(z['ids'],z['poses'],strict=True))
    assert all(lap(i)!=n and i%8!=4 for i in source)
    origin=digest(folder/'track.npz')
    target=Lap(ROOT/'odom',other/'frames',K,n)
    retained=[Lap(ROOT/'odom',folder/'frames',K,v,mode='dense') for v in LAPS if v!=n]
    ns=np.load(Path(os.environ['LAST'])/'corridor/indoor_retry_1219/eval_ns.npy')
    X,stats,poses=localize(target,retained,source,LINK,ns,n,include_sensors=True)
    initial=np.load(ROOT/f'center/splits/{n}/queries.npy')
    assert np.array_equal(np.isfinite(initial),np.isfinite(X))
    np.save(folder/'graph.npy',X)
    ids=np.array([i for i in source if i%8==3])
    cams=np.stack([source[i] for i in ids])
    which=np.array([lap(i) for i in ids])
    @lru_cache(maxsize=60)
    def sensor(i):
        assert i%8 in (3,0)
        path=other if lap(i)==n else folder
        ref=held if lap(i)==n else expected
        b=decompress((path/'frames'/str(i)).read_bytes())
        assert sha256(b).hexdigest()==ref[i]
        z=np.frombuffer(b,'<u2',offset=921600).reshape(480,640).astype('f')*.001
        return samples(z,K)
    Y=X.copy()
    Z=X.copy()
    counts=[]
    for k in queries(n):
        row=dict(present=int(np.isfinite(X[k]).all()),local=0,balanced=0,tested=0,accepted=0,local_m=0.,guarded_m=0.)
        if row['present']:
            assert k-1 in poses and k-1 in held
            T=poses[k-1]
            where=pose_cost(cams,T)
            def refs(index):return [(cams[j],sensor(ids[j])) for j in index]
            nearest=refs(np.argsort(where,kind='stable')[:4])
            U,ok,d=refine(T,sensor(k-1),nearest,K)
            if ok:
                Y[k]=U@np.linalg.solve(T,X[k])
                row.update(local=1,local_m=d)
            groups=[]
            for a in retained:
                part=np.flatnonzero(which==a.n)
                groups.append(refs(part[np.argsort(where[part],kind='stable')[:2]]))
            # Alternative: require support from both retained laps and an earlier non-query frame.
            V,ok,d=refine(T,sensor(k-1),groups[0]+groups[1],K)
            row['balanced']=int(ok)
            if ok and k-4 in poses and k-4 in held:
                v,N,valid,check=sensor(k-4)
                test=v[valid&check]
                if len(test)>=50:
                    row['tested']=1
                    B=poses[k-4]
                    S=V@np.linalg.solve(T,B)
                    delta=[alignment(test,B,g,K,.40)-alignment(test,S,g,K,.40) for g in groups]
                    if min(delta)>0 and np.mean(delta)>.0005:
                        Z[k]=V@np.linalg.solve(T,X[k])
                        row.update(accepted=1,guarded_m=d)
        counts.append(row)
        if not len(counts)%80:print(n,len(counts),flush=True)
    assert digest(folder/'track.npz')==origin
    for a in (Y,Z):assert np.array_equal(np.isfinite(X),np.isfinite(a))
    np.save(folder/'queries.npy',Y)
    np.savez(OUT/f'poses_{n}.npz',local=Y,guarded=Z)
    data=dict(fold=n,track=origin,graph=digest(folder/'graph.npy'),queries=digest(folder/'queries.npy'),views=len(counts),**{k:sum(r[k] for r in counts) for k in counts[0]})
    publish(OUT,f'local_{n}',[data])
    print(data,flush=True)


if __name__=='__main__':
    if sys.argv[1]=='collect':
        rows=[read(OUT/f'local_{n}.csv')[0] for n in (1,2,3)]
        assert sum(int(r['views'])-int(r['present']) for r in rows)==6
        publish(Path('results/v3r'),'localization',rows)
    else:run(int(sys.argv[1]))
