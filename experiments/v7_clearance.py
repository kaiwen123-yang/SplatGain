"""After sealing, test the two *near* lateral hypotheses at every fixed centre.

These are hypothetical points on a camera-facing tangent plane. A source may
have measured a background point anywhere else. Only diagnostics consume ix/ref.
"""
import os
import sys
import numpy as np
from experiments.v7_trace import SCENES,TOTAL,frames,BANK,inputs,ROOT
from experiments.v4_queue import run
from experiments.v4_sources import read
from experiments.v4_controls import save


def project(ix,ref,K,T,k,poses,z):
    h,w=z.shape[1:]
    y,x=np.divmod(ix,w)
    vectors=np.stack([x,y,np.ones_like(x)],-1)@np.linalg.inv(K).T
    def lift(dep):
        p=(vectors*dep[...,None])@T[:3,:3].T+T[:3,3]
        f=(p[:,None]-poses[None,:,None,:3,3])@poses[None,:,:3,:3]
        d=f[...,2]
        u=np.rint(f[...,0]*k[0]/d.clip(.01)+k[2]).astype(int)
        v=np.rint(f[...,1]*k[1]/d.clip(.01)+k[3]).astype(int)
        ok=(u>=0)&(u<w)&(v>=0)&(v<h)&(d>.10)
        address=np.where(ok,v*w+u,-1)
        obs=z[np.arange(len(z))[None,:,None],v.clip(0,h-1),u.clip(0,w-1)]/5000.
        meas=ok&(obs>=.3)&(obs<=8.)
        unique=(np.diff(np.sort(address,axis=2),axis=2)>0).all(2)&ok.all(2)
        return address,obs-d,meas,unique
    _,delta,valid,distinct=lift(ref)
    matched=(valid&(abs(delta)<=.03)).all(2)&distinct
    assert matched.any(1).all()
    addr,residual,signal,distinct=lift(np.broadcast_to(ref[:,1:2],ref.shape))
    assert np.allclose(delta[:,:,1],residual[:,:,1],atol=1.e-6)
    center=signal[:,:,1]&(abs(residual[:,:,1])<=.03)
    both=signal[:,:,[0,2]]
    dz=residual[:,:,[0,2]]
    result={}
    for key,eligible in (("all",center),("same",matched)):
        allowed=eligible&distinct
        support=allowed[:,:,None]&both
        through=support&(dz>.10)
        occupied=support&(abs(dz)<=.03)
        n=through.sum(1)
        solid=occupied.sum(1)
        useful=((support.sum(1)>0).all(1))
        common=through.all(2)
        clear=(n>0).all(1)
        shared=common.any(1)
        two=(n>=2).all(1)
        major=(n>solid).all(1)
        disagree=(solid>0).any(1)
        record=dict(valid_projection=allowed.any(1),both_measured=useful,
              free_left=n[:,0]>0,free_right=n[:,1]>0,one_or_both=through.any((1,2)),
              separate=clear&~shared,both_free=clear,common=shared,double_common=common.sum(1)>=2,
              double_each=two,majority=major,clean=clear&~disagree,double_clean=two&~disagree,
              both_occupied=occupied.all(2).any(1),any_occupied=disagree,conflict=clear&disagree,
              insufficient=~useful,no_pass=useful&~through.any((1,2)),one=useful&((n>0).sum(1)==1))
        assert np.all(record["insufficient"].astype(int)+record["no_pass"]+record["one"]+clear==1)
        result.update({key+"_"+k:v for k,v in record.items()})
    assert not (result["same_both_free"]&~result["all_both_free"]).any()
    return result


def work(scene):
    _,z,k,poses,_=inputs(BANK/scene)
    rows=[]
    for i,q,*unused in frames(scene):
        for r in TOTAL:
            f=ROOT/"trace"/scene/f"{i}_{r}.npz"
            if not f.exists():
                continue
            with np.load(f,allow_pickle=False)as t:
                assert q.depth.shape==z.shape[1:]
                ix,ref=t["ix"],t["ref"]
                data=project(ix,ref,q.K,q.pose,k,poses,z)
                rows.append(dict(scene=scene,view=i,radius=r,n=len(ix),
                    **{k:int(mask.sum())for k,mask in data.items()}))
                dest=ROOT/"clearance"/scene
                dest.mkdir(parents=True,exist_ok=True)
                np.savez_compressed(dest/f"{i}_{r}.npz",ix=ix,**data)
    save("clearance_"+scene,rows)


if __name__=="__main__":
    os.umask(0o077)
    if sys.argv[1:]:
        work(sys.argv[1])
    else:
        jobs={s:(set(),"v7_clearance",[s],[f"results/clearance_{s}.csv"])for s in SCENES}
        run("clearance",jobs,4)
        rows=[v for s in SCENES for v in read(ROOT/"results"/("clearance_"+s+".csv"))]
        for r,n in TOTAL.items():
            assert sum(int(q["n"])for q in rows if int(q["radius"])==r)==n
        save("clearance",rows)
