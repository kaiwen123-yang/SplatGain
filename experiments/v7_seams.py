"""Detect invented gaps on high-contrast, nearly flat, fully measured object interiors."""
import os
import sys
import numpy as np
import torch
from experiments.v7_map import ROOT,setup,run,emit,read
from experiments.v7_assay import registered,frames,SCENES
from experiments.v7_contrast import contrast
from experiments.eth_maps import planes,draw


def solids(q,obj,r):
    """One direction per contiguous centre, split by measured appearance contrast."""
    H,W=obj.shape
    y,x=np.where(obj)
    p=(y*W+x)
    depth=q.depth.flatten()
    groups=[]
    for dy,dx in [(0,1),(1,0),(1,1),(1,-1)]:
        ix=p[:,None]+np.arange(-1,2)*r*(dy*W+dx)
        keep=(x>=r)&(x<W-r)&(y>=r)&(y<H-r)
        ix=ix[keep]
        z=depth[ix]
        valid=obj.ravel()[ix].all(1)&(z>=.3).all(1)&(z<=8.).all(1)&(np.ptp(z,axis=1)<=.03)
        groups.append(ix[valid])
    ix=np.concatenate(groups)
    # Pick one direction per centre; use a fixed order, not the largest error.
    _,idx=np.unique(ix[:,1],return_index=True)
    ix=ix[idx]
    colors=contrast(q.rgb.reshape(-1,3)[ix].astype("f")/255.)
    return ix,depth[ix],colors>.04


def counts(occ,truth,old,label):
    pred=occ
    full=(pred>0).all(1)
    intact=full&((abs(pred-truth)<=.10).all(1))
    torn=full&((np.minimum(pred[:,0],pred[:,2])-pred[:,1])>.10)
    hole=(pred<=0).any(1)
    behind=((pred>truth+.10)&(pred>0)).any(1)
    before=(old>0).all(1)&(abs(old-truth)<=.10).all(1)
    result=dict(n=len(pred),intact=intact.sum(),ridge=torn.sum(),hole=hole.sum(),deep=behind.sum(),
                damaged=(before&~intact).sum(),healed=(~before&intact).sum(),reference=before.sum())
    return {label+k:int(v)for k,v in result.items()}


@torch.inference_mode()
def measure(stage,s):
    setup()
    torch.cuda.set_per_process_memory_fraction(.12)
    tables=frames(s)
    cache=[]
    for i,q,_,ctx,sensor,obj,_ in tables:
        cache.append((q,{r:solids(q,obj,r)for r in (3,7)}))
    baseline={}
    rows=[]
    for index,(name,g)in enumerate(registered(s,stage,"direct")):
        cloud=planes(torch.tensor(g,device="cuda"))
        if index==0:
            assert name=="input"
        acc={r:{} for r in (3,7)}
        for j,(q,tests) in enumerate(cache):
            _,z=draw(cloud,q.pose,q.K,q.depth.shape)
            for r,(ix,target,high)in tests.items():
                values=z.ravel()[ix].astype("d")
                if index==0:
                    baseline[j,r]=values
                for region,pick in (("pattern_",high),("flat_",~high)):
                    count=counts(values[pick],target[pick],baseline[j,r][pick],region)
                    for k,v in count.items():
                        acc[r][k]=acc[r].get(k,0)+v
        for r in (3,7):
            rows.append(dict(scene=s,arm=name,radius=r,**acc[r]))
    emit.save(f"seams_{stage}_{s}",rows)


if __name__=="__main__":
    os.umask(0o077)
    stage=sys.argv[1]
    assert stage.isidentifier()
    if len(sys.argv)>2:
        measure(stage,sys.argv[2])
    else:
        assert (ROOT/"receipts"/(stage+".json")).exists()
        group="seams_"+stage
        jobs={s:(set(),"v7_seams",[stage,s],[f"results/{group}_{s}.csv"]) for s in SCENES}
        run(group,jobs,4)
        emit.save(group,[q for s in SCENES for q in read(ROOT/"results"/(group+"_"+s+".csv"))])
