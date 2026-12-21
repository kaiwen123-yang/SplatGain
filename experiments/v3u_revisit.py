"""Before/after pose change at three refolding budgets. No revised support in ranking."""
from experiments.v3t_replay import (BASE,OUT,Path,os,sys,np,score,keep,verify,sha256,
    lru_cache,decompress,Ledger,revise,publish,read)
PUB=Path(__file__).resolve().parents[1]/'results/v3u'

def run(n):
    root=Path(os.environ['COR'])/f'paths/{n}'
    spec,rows=verify(root)
    keys=keep(n)
    hashes={int(r['id']):r['sha'] for r in rows}
    def poses(name):
        with np.load(root/name) as p:
            assert np.array_equal(p['ids'],keys)
            return dict(zip(p['ids'],p['poses'],strict=True))
    old,new=poses('prior.npz'),poses('track.npz')
    @lru_cache(maxsize=48)
    def frame(i):
        raw=decompress((root/'frames'/str(i)).read_bytes())
        assert sha256(raw).hexdigest()==hashes[i]
        return np.frombuffer(raw,'u1',count=921600).reshape(480,640,3),np.frombuffer(raw,'<u2',offset=921600).reshape(480,640)
    records=[]
    for j,k in enumerate(keys[1::3]):
        with np.load(BASE/f'boards/{n}/input/ledger/{k}.npz') as z:
            ids,K,v,stale,pix,w=map(z.__getitem__,['ids','K','values','stale','pixels','old_weights'])
            assert ids[0]==k and set(ids)<=set(keys)
            motion=score(ids,K,v,old,new)
            # Bias priority toward surfaces carrying previously fused secondary views.
            share=w[1:].sum(0)/w.sum(0).clip(1.e-8)
            strategy=motion*(.2+share)
            count=len(motion)
            rand=np.random.default_rng([407,n,j]).permutation(count)
            ranks=[('uniform',rand),('motion',np.lexsort((rand,-motion))),('support',np.lexsort((rand,-strategy)))]
            # Refold half the actual rows, nested lower budgets use the same replay.
            top=ranks[-1][1][:(count+1)//2]
            uv=np.stack([pix[0,top]%640,pix[0,top]//640],1).astype('i4')
            test=revise(list(ids),[frame(i) for i in ids],old,new,K,uv)[2].fuse()[0]
            full=Ledger(ids,pix,v,z['weight']).fuse()[0]
            assert np.allclose(test,full[top],atol=3.e-6,rtol=0)
            changed=((z['old_pixels']!=pix)&((z['weight']>0)|(w>0))).any(0)
        error=np.linalg.norm(stale[:,:3]-full[:,:3],axis=1)
        for method,order in ranks:
            for d in (8,4,2):
                indices=order[:(count+d-1)//d]
                residual=error.copy()
                residual[indices]=0
                records.append(dict(fold=n,block=j,method=method,denom=d,rows=count,used=len(indices),
                    error=float(residual.sum(dtype=float)),over_cm=int((residual>.01).sum()),changed=int(changed.sum()),
                    covered=int(changed[indices].sum()),maximum=float(residual.max())))
        if j%100==0:print(n,j,flush=True)
    assert len(records)==spec['anchors']*9
    publish(OUT,f'local_{n}',records)

def collect():
    r=sum((read(OUT/f'local_{n}.csv') for n in range(1,4)),[])
    assert len(r)==2316*9
    out=[]
    for fold in '1230':
        for name in ['uniform','motion','support']:
            for d in (8,4,2):
                rows=[x for x in r if x['method']==name and int(x['denom'])==d and fold in (x['fold'],'0')]
                def total(k):return sum(float(x[k]) for x in rows)
                result=dict(fold=fold,method=name,denom=d,blocks=len(rows),rows=int(total('rows')),used=int(total('used')),
                     mae_mm=1000*total('error')/total('rows'),over_cm=int(total('over_cm')),
                     coverage_pct=100*total('covered')/max(1,total('changed')),max_cm=100*max(float(x['maximum']) for x in rows))
                if name!='support' and d==4:
                    prev,=[x for x in read(PUB.parent/'v3t/local_replay.csv') if x['fold']==fold and x['method']==name]
                    assert abs(float(prev['mae_mm'])-result['mae_mm'])<1.e-7
                out.append(result)
                if fold=='0':print(result)
    publish(PUB,'revisit',out)
if __name__=='__main__':
    if sys.argv[1]=='collect':collect()
    else:run(int(sys.argv[1]))
