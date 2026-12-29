"""Post-seal spatial diagnostics on previously used dev queries; not visible during map generation."""
import sys
import os

import numpy as np
import torch
from experiments.v7_map import ROOT,source,read,run,setup,emit,MODES,reference
from experiments.v7_partition import PROBES
from experiments.v7_barrier import previous
from experiments.v7_visits import split
from experiments.v5_summary import verify_group
from experiments import v5_score as score
from splatgain.v7_visits import votes
from splatgain.v3x_compact import unpack

METHODS=("compact","protected","joint_11","posterior_care","gate")
CATEGORIES=("all","ok","miss","near","far","damage","rescue","new_front","harm_from_protected","heal_from_protected")
STRIDE=64


def fields(s,m):
    from experiments.v3w_quality import planes
    result={"compact":planes(score.device(unpack(reference(s,m).read_bytes())))}
    for a,tag,arm in (("protected","route_eval","protected"),("joint_11","route_eval","joint_11"),
                     ("posterior_care","renew","posterior_care"),("gate","decision","joint_11")):
        g,_=previous(s,m,tag,arm)
        result[a]=planes(score.device(g))
    return result


def classify(z,valid,ref):
    seen=(z>0)&valid
    delta=z-ref
    return torch.stack([valid,seen&(delta.abs()<=.1),valid&~seen,
                   seen&(delta<-.1),seen&(delta>.1)],-1)


def projected(packed,height,depth,rgb,k,T,groups):
    # Query points are used exclusively in the independent post-seal diagnostic.
    origin,rays,colour=packed
    n=len(height)
    g=origin.new_zeros(n,14)
    g[:,:3]=origin+rays*height.float()[:,None]
    g[:,3]=1.
    g[:,7:10]=.01
    g[:,10]=1.
    g[:,11:]=colour
    p=votes(g,k,T,depth,rgb,groups)
    p[height<=0]=0.
    weak=(p[...,8]>0)
    strict=(p[...,2]>0)
    study=dict(projected=(p[...,0]>0).any(-1),measured=(p[...,1]>0).any(-1),
              single=weak.sum(-1)==1,both=weak.all(-1),absent=~weak.any(-1),
              centre=strict.any(-1),centre_both=strict.all(-1),
              through=(p[...,5]>0).any(-1),both_clear=(p[...,5]>0).all(-1),
              similar=(p[...,7]>0).any(-1),similar_both=(p[...,7]>0).all(-1))
    return study


@torch.inference_mode()
def inspect(s,m):
    assert s in PROBES and m in MODES
    setup()
    torch.cuda.set_per_process_memory_fraction(.071)
    import gsplat
    torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cudnn.allow_tf32=False
    c,z,intrinsics,T,_=source(s,m)
    depth=score.device(z.astype("f")/5000.)
    rgb=score.device(c)
    groups=split(s,len(T))
    maps=fields(s,m)
    tally={a:torch.zeros(5,dtype=torch.long,device="cuda")for a in METHODS}
    bins={a:{} for a in METHODS}
    frame_count=lost_count=0
    def flush(batch):
        nonlocal frame_count,lost_count
        K,V,c,d,valid,edge,lines,lost=score.geometry(batch)
        frame_count+=len(batch)
        lost_count+=int(lost.sum())
        h,w=c.shape[1:3]
        ids=(valid&(~lost[:,None,None])).flatten().nonzero().flatten()
        # Deterministic phase, equal for all maps. No choice based on the depth residual.
        pos=ids[(frame_count*29)%STRIDE::STRIDE]
        loc=pos//(h*w)
        x=pos%w
        y=pos//w%h
        z=d.flatten()[pos]
        colors=c.reshape(-1,3)[pos].float()/255.
        translation=score.device(np.stack([q[0]if np.isfinite(q[0]).all()else np.eye(4)for q in batch]).astype("f"))
        origin=translation[loc,:3,3]
        uv=torch.stack([(x+.5-K[loc,0,2])/K[loc,0,0],(y+.5-K[loc,1,2])/K[loc,1,1],
                        torch.ones_like(x).float()],-1)
        rays=(translation[loc,:3,:3]@uv[...,None]).squeeze(-1)
        all_values={}
        for a,cloud in maps.items():
            out,alpha,_=gsplat.rasterization(*cloud[:5],V,K,w,h,packed=False,eps2d=.09,near_plane=.05,
                           sh_degree=cloud[5],render_mode="RGB+ED",backgrounds=V.new_full((len(V),3),.05))
            pred=torch.where(alpha[...,0]>=.5,out[...,3],0.).double()
            pred[lost]=0.
            result=classify(pred,valid,d)
            tally[a]+=result.sum((0,1,2))
            all_values[a]=(pred.flatten()[pos],result.reshape(-1,5)[pos])
        if len(pos)==0:
            return
        def assess(hypothesis):
            return projected((origin,rays,colors),hypothesis,depth,rgb,intrinsics,T,groups)
        honest=assess(z)
        ok=all_values["compact"][1][:,1]
        close=all_values["compact"][1][:,3]
        protected=all_values["protected"][1][:,1]
        for a,(q,conditions)in all_values.items():
            projected_field=assess(q)
            current=conditions[:,1]
            masks=torch.stack([*conditions.unbind(-1),ok&~current,~ok&current,
                           ~close&conditions[:,3],protected&~current,~protected&current],-1)
            questions=dict(sample=honest["absent"]|~honest["absent"],
                 **{"target_"+k:v for k,v in honest.items()},**{"field_"+k:v for k,v in projected_field.items()},
                 dual=honest["both"]&projected_field["both"],target_only=honest["both"]&projected_field["absent"],
                 phantom_only=honest["absent"]&projected_field["both"],
                 target_strong=honest["centre_both"]&~honest["through"],field_clear=projected_field["both_clear"]&projected_field["absent"])
            # Each batch has fewer than 2^24 samples. FP32 integer sums are exact in this range.
            values=(masks.float().T@torch.stack(list(questions.values()),1).float()).long()
            for j,name in enumerate(questions):
                bins[a][name]=bins[a].get(name,0)+values[:,j]
    batch=[]
    for item in score.probes(s):
        batch.append(item)
        if len(batch)==score.BATCH:
            flush(batch)
            batch.clear()
    if batch:
        flush(batch)
    rows=[]
    for a in METHODS:
        tag="decision"if a=="gate"else "renew"if a=="posterior_care"else "route_eval"
        control="joint_11"if a=="gate"else a
        q,=[r for r in read(ROOT/tag/m/"results"/f"panel_{s}.csv") if r["arm"]==control]
        assert [int(q[t])for t in ("valid","ok10","miss","close","distant")]==tally[a].tolist(),(a,tally[a].tolist())
        assert int(q["views"])==frame_count and int(q["lost"])==lost_count
        for i,label in enumerate(CATEGORIES):
            rows.append(dict(scene=s,start=m,arm=a,subset=label,views=frame_count,lost=lost_count,
                     **{k:int(v[i])for k,v in bins[a].items()}))
    emit.save(f"aligned_rays_{m}_{s}",rows)


if __name__=="__main__":
    os.umask(0o077)
    if sys.argv[1:]:
        inspect(*sys.argv[1:])
    else:
        verify_group(ROOT,"renew",36)
        jobs={m+"_"+s:(set(),"v7_ambiguity",[s,m],[f"results/aligned_rays_{m}_{s}.csv"])
            for m in MODES for s in PROBES}
        run("aligned_rays",jobs,2)
        emit.save("ambiguity",[t for m in MODES for s in PROBES for t in read(ROOT/f"results/aligned_rays_{m}_{s}.csv")])
