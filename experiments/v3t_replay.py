"""Localized source replay against the exact all-source fold, never scoring queries during selection."""
from pathlib import Path
import sys,os
import numpy as np
from functools import lru_cache
from hashlib import sha256
from lz4.frame import decompress
from experiments.v3j_protocol import keep,verify
from experiments.v3h_stream_report import read,publish
from splatgain.v3i_fusion import Ledger,project,world,revise

BASE=Path(os.environ['BASE'])
OUT=BASE/'run/output'
PUB=Path(__file__).resolve().parents[1]/'results/v3t'

def score(ids,K,values,prior,corrected):
    anchor=ids[0]
    p=values[0,:,:3] # immutable raw anchor measurement
    danger=np.zeros(len(p))
    for k in ids[1:]:
        X=world(p,np.linalg.solve(prior[k],prior[anchor]))
        Y=world(p,np.linalg.solve(corrected[k],corrected[anchor]))
        a,b=project(X,K),project(Y,K)
        fa=(X[:,2]>.05)&(a[:,0]>=-.5)&(a[:,0]<639.5)&(a[:,1]>=-.5)&(a[:,1]<479.5)
        fb=(Y[:,2]>.05)&(b[:,0]>=-.5)&(b[:,0]<639.5)&(b[:,1]>=-.5)&(b[:,1]<479.5)
        crosses=(np.rint(a)!=np.rint(b)).any(1)|(fa!=fb)
        # Old supports and newly observable sources both count. Saturate very long shifts.
        d=np.linalg.norm(a-b,axis=1).clip(max=12.)
        danger+=(fa|fb)*(crosses.astype(float)+d/12.+np.minimum(1.,abs(X[:,2]-Y[:,2])/.05))
    return danger

def run(n):
    root=Path(os.environ['COR'])/f'paths/{n}'
    spec,rows=verify(root)
    keys=keep(n)
    hashes={int(r['id']):r['sha'] for r in rows}
    def poses(name):
        with np.load(root/name) as p:
            assert np.array_equal(p['ids'],keys)
            return dict(zip(p['ids'],p['poses'],strict=True))
    old=poses('prior.npz')
    new=poses('track.npz')
    @lru_cache(maxsize=48)
    def frame(i):
        raw=decompress((root/'frames'/str(i)).read_bytes())
        assert sha256(raw).hexdigest()==hashes[i]
        return np.frombuffer(raw,'u1',count=921600).reshape(480,640,3),np.frombuffer(raw,'<u2',offset=921600).reshape(480,640)
    records=[]
    for j,k in enumerate(keys[1::3]):
        with np.load(BASE/f'boards/{n}/input/ledger/{k}.npz') as pack:
            ids,K,values,stale,pix=map(pack.__getitem__,['ids','K','values','stale','pixels'])
            assert int(ids[0])==k and set(ids)<=set(keys)
            ranking=score(ids,K,values,old,new)
            count=len(ranking)
            total=(count+3)//4
            rng=np.random.default_rng([407,n,j])
            random=rng.permutation(count)
            ranked=np.lexsort((random,-ranking))
            # Selection is frozen before measuring any updated non-anchor pixel.
            ids4=ranked[:total]
            uv=np.stack([pix[0,ids4]%640,pix[0,ids4]//640],1).astype('i4')
            target=revise(list(ids),[frame(i) for i in ids],old,new,K,uv)[2].fuse()[0]
            full=Ledger(ids,pix,values,pack['weight']).fuse()[0]
            assert np.allclose(target,full[ids4],atol=3.e-6,rtol=0)
            changed=((pack['old_pixels']!=pix)&((pack['weight']>0)|(pack['old_weights']>0))).any(0)
        error=np.linalg.norm(stale[:,:3]-full[:,:3],axis=1)
        for method,use in [('frozen',ranked[:0]),('uniform',random[:total]),('motion',ids4)]:
            residual=error.copy()
            residual[use]=0
            records.append(dict(fold=n,block=j,method=method,rows=count,refolded=len(use),
               discrepancy_m=float(residual.sum(dtype=float)),over_1cm=int((residual>.01).sum()),
               changed=int(changed.sum()),covered=int(changed[use].sum()),max_m=float(residual.max())))
        if j%100==0:print(n,j,flush=True)
    assert len(records)==spec['anchors']*3
    publish(OUT,f'replay_{n}',records)
def collect():
    rows=sum([read(OUT/f'replay_{k}.csv') for k in (1,2,3)],[])
    assert len(rows)==2316*3
    out=[]
    for n in ('1','2','3','0'):
        for method in ('frozen','uniform','motion'):
            data=[r for r in rows if r['method']==method and (n=='0' or r['fold']==n)]
            def total(k):return sum(float(r[k]) for r in data)
            out.append(dict(fold=n,method=method,blocks=len(data),rows=int(total('rows')),refolded=int(total('refolded')),
                mae_mm=1000*total('discrepancy_m')/total('rows'),over_1cm=int(total('over_1cm')),
                changed=int(total('changed')),coverage_pct=100*total('covered')/max(1,total('changed'))))
            if n=='0':print(out[-1])
    publish(PUB,'local_replay',out)
if __name__=='__main__':
    if sys.argv[1]=='collect':collect()
    else:run(int(sys.argv[1]))
