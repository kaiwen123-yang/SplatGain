"""Internal evaluation against known removals, separate from surveyed-depth intervention labels."""
import os
import sys
import torch
import numpy as np
from experiments.v7_owner import VALID,VARIANTS,SEEDS
from experiments.v7_map import ROOT,run,emit,read,setup
from experiments.v7_intervene import ap
from experiments import v7_factorial as known
from experiments.v5_summary import verify_group
from splatgain.v7_windows import WINDOWS

COMMON=("joint","pooled","outer","both","local")


def model(family):
    if family=="G":
        from experiments import v7_owner as network
        from experiments.v7_windows import block
    elif family=="H":
        from experiments import v7_competition as network
        from experiments.v7_radiometry import block
    elif family=="I":
        from experiments import v7_restoration as network
        from experiments.v7_radiometry import block
    else:
        raise ValueError(family)
    return network,block


def measures(prob,y,ordinary):
    keep=y>=0
    p=prob.argmax(-1)
    c=np.bincount(y[keep]*4+p[keep],minlength=16).reshape(4,4)
    others=ordinary>=0
    r=np.bincount(ordinary[others]*4+p[others],minlength=16).reshape(4,4)
    values={f"{k}{i}{j}":int(t[i,j])for k,t in (("c",c),("s",r))for i in range(4)for j in range(4)}
    values.update({f"ap{i}":ap(prob[keep,i],y[keep]==i)for i in range(4)})
    values.update(brier=float(np.mean(np.sum((prob[keep]-np.eye(4)[y[keep]])**2,-1))),
                 n=int(keep.sum()),reference_n=int(others.sum()))
    return values


@torch.inference_mode()
def evaluate(family,j,kind):
    setup()
    torch.cuda.set_per_process_memory_fraction(.08)
    net,block=model(family)
    network,digest=net.restore(kind,j)
    records=[]
    for s in VALID:
        for v in VARIANTS:
            samples=[]
            solutions=[]
            for i in range(WINDOWS):
                b,y=block(s,v,i,True)
                z=known.target(s,v,i)
                with torch.autocast("cuda",dtype=torch.bfloat16):
                    pred=network(b)
                pose=2.5*torch.tanh(pred["x"]/2.5)
                keep=b["match"]
                expected=(z["displacement"]*b["L"][...,:3]).sum(-1)
                got=pred["uv"][...,0]
                r=pred["prob"]
                a=pred["restoration"].softmax(-1)if family=="I"else r
                samples.append((r,a,z["restore"],y["cause"],keep,expected,got))
                solutions.append(pose)
            policy,causal,ytrue,ordinary,valid,axial,observed=[torch.cat(q).cpu().numpy()for q in zip(*samples)]
            assert np.isfinite(policy).all()and np.isfinite(causal).all() and np.isfinite(observed).all()
            mean=torch.stack(solutions).median(0).values
            residual=mean[1:]-y["goal"][1:]
            inputs=y["goal"][1:]
            def distance(x,begin):
                return float(x[:,begin:begin+3].norm(dim=-1).mean())*(20 if not begin else 10)
            shifted=valid&(np.abs(axial)>.1)
            def mae(a,mask):
                return float(np.abs(a[mask]).mean()*20)if mask.any()else -1.
            row=dict(family=family,kind=kind,seed=j,scene=s,variant=v,model=digest,
                 before_mm=distance(inputs,0),before_mrad=distance(inputs,3),after_mm=distance(residual,0),
                 after_mrad=distance(residual,3),matches=int(valid.sum()),moving=int(shifted.sum()),
                 static_mm=mae(axial-observed,valid&~shifted),shift_mm=mae(axial-observed,shifted),
                 shift_origin=mae(axial,shifted),static_origin=mae(axial,valid&~shifted))
            for head,score in (("policy",policy),("restoration",causal)):
                if head=="restoration"and family!="I":
                    continue
                records.append(dict(**row,head=head,**measures(score.reshape(-1,4),ytrue.ravel(),ordinary.ravel())))
            print(kind,s,v,round(row["after_mm"],4),round(row["static_mm"],4))
    emit.save(f"effects_{family.lower()}_{j}_{kind}",records)


if __name__=="__main__":
    os.umask(0o077)
    torch.set_num_threads(1)
    family=sys.argv[1]
    seed=int(sys.argv[2])
    assert family in ("G","H","I")and seed in SEEDS
    prefix=f"effects_{family.lower()}_{seed}"
    if sys.argv[3:]:
        evaluate(family,seed,sys.argv[3])
    else:
        verify_group(ROOT,"interventions",6)
        module,_=model(family)
        actors=tuple(module.KINDS)+("local",)
        for k in actors:
            module.verify(k,seed)
        tasks={k:(set(),"v7_effects",[family,str(seed),k],[f"results/{prefix}_{k}.csv"])for k in actors}
        run(prefix,tasks,3)
        emit.save(prefix,[r for k in actors for r in read(ROOT/"results"/(prefix+"_"+k+".csv"))])
