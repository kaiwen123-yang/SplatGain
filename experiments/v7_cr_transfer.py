"""Raw camera reprojection without Gaussians, on original or denser writing sets."""
import hashlib
import sys
from experiments.v7_cr_common import (inputs,init,draw,gpu,decode,map_bytes,batches,partitions,
        Counts,certify,save,collect,torch,np,COR,read,decompress)
from experiments.v7_cr_rays import warp
from experiments.v7_relocate import saved


def dense(n,ids,c,z,T):
    folder=COR/"paths"/str(n)
    table={int(x["id"]):x["sha"]for x in read(folder/"list.csv")}
    with np.load(folder/"track.npz")as item:
        index,poses=item["ids"],item["poses"]
    assert set(table)==set(index) and all(i%8!=4 for i in index)
    all_depth=torch.empty((len(index),480,640),device="cuda",dtype=torch.int32)
    cursor=0
    for j,i in enumerate(index):
        raw=decompress((folder/"frames"/str(i)).read_bytes())
        assert hashlib.sha256(raw).hexdigest()==table[i] and len(raw)==1536000
        d=np.frombuffer(raw,"<u2",offset=921600).reshape(480,640)
        if i%32==0:
            assert ids[cursor]==i and np.array_equal(z[cursor],d*5)
            assert np.array_equal(c[cursor],np.frombuffer(raw,np.uint8,count=921600).reshape(480,640,3))
            assert np.allclose(poses[j],T[cursor],atol=1.e-10,rtol=0)
            cursor+=1
        all_depth[j].copy_(torch.from_numpy(d.astype("i")))
    assert cursor==len(T)
    return poses,all_depth


def project(Q,T,K,depth,views=12):
    offset=np.linalg.norm(Q[:,None,:3,3]-T[None,:,:3,3],axis=2)
    score=offset+1.4*(1-Q[:,:3,2]@T[:,:3,2].T)
    near=np.argsort(score,axis=1,kind="stable")[:,:views]
    W=depth[gpu(near,torch.long)].float()*.001
    return warp(W,np.linalg.inv(Q)[:,None]@T[near],K)


def middle(a):
    # Average of the two central observations for even support counts.
    v=a.masked_fill(a==0,torch.inf).sort(1).values
    m=(a>0).sum(1,keepdims=True)
    lo=v.gather(1,((m-1)//2).clamp_min(0))
    hi=v.gather(1,m//2)
    return torch.where(m>0,(lo+hi)*.5,0.)[:,0]


@torch.inference_mode()
def analyze(n):
    init()
    r,c,z,k,T,ids,_,_=inputs(n)
    K=r["K"]
    P=saved(n)["full"]
    g=gpu(decode(map_bytes("lap"+str(n))))
    D=gpu(z//5,torch.int)
    U,all_depth=dense(n,ids,c,z,T)
    count=Counts(n)
    for ix,Q,d,lost in batches(r,size=3):
        ref,_=draw(g,Q,K,lost)
        bands=partitions(d,lost)
        for pose,H in (("",Q),("full_",np.where(r["valid"][ix,None,None],P[ix],Q))):
            compare=ref if not pose else draw(g,H,K,lost)[0]
            for name,A,Z in (("writes",T,D),("dense",U,all_depth)):
                p=project(H,A,K,Z)
                p[lost]=0
                avg=middle(p)
                if not pose and name=="writes":
                    supported=(p>0)&((p.double()-d[:,None]).abs()<=.1)
                    votes=supported.sum(1)
                    bands.update(zero=(d>0)&(votes==0),one=(d>0)&(votes==1),many=(d>0)&(votes>=2))
                prefix=pose+name
                count.add(prefix+"_nearest",p[:,0],d,ref,bands)
                count.add(prefix+"_median",avg,d,ref,bands)
                count.add(prefix+"_backfill",torch.where(avg>0,avg,compare),d,ref,bands)
                # This is an explicitly retrospective, truth-assisted diagnostic, never a prediction.
                e=torch.where(p>0,(p.double()-d[:,None]).abs(),torch.inf)
                candidate=p.gather(1,e.argmin(1,keepdim=True))[:,0]
                count.add(prefix+"_oracle",candidate,d,ref,bands)
            count.add(pose+"map",compare,d,ref,bands)
    rows=count.rows()
    certify(n,rows)
    save("cr_transfer_"+str(n),rows)
    save("cr_inputs_"+str(n),[dict(fold=n,writes=len(ids),exact_rgbd=len(ids),
        registered=len(U),queries=len(P),lost=int((~r["valid"]).sum()))])


if __name__=="__main__":
    if sys.argv[1:]:
        analyze(int(sys.argv[1]))
    else:
        collect("cr_transfer","v7_cr_transfer",["cr_transfer","cr_inputs"])
