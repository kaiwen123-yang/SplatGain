"""Value calibration on the four internal objects. Targets are consumed only after prediction."""

import sys
import torch
from experiments.v7_countervalue import restore,data,base,ROOT,run,verify_group,emit,read
from experiments.v7_counter_grid import ACTORS,SEEDS
from splatgain.v7_countervalue import allocation,cost

ROLES=("camera","old","birth")
STAT=("valid","positive","negative","predicted","correct","wrong","stopped","stopped_bad","marked_gain",
      "marked_loss","abs_target","abs_error","abs_scrambled","target_sum","pred_sum","accepted_sum","rejected_sum")


def diagnostics(out,y):
    # Real-world reference plus a locally linear candidate. Not a full render.
    z=y["y"].float()
    trusted=(z>=.30)&(z<=8.)&out["trusted"]
    base=out["current"]
    options=base[...,None,:]+out["action"]
    before=cost(base[...,0],base[...,1],z)
    after=cost(options[...,0],options[...,1],z[...,None])
    target=allocation(((before[...,None]-after)/.075).tanh())
    pred=out["shares"]
    permit=out["factors"]>.5
    positive=target>.045
    negative=target<-.045
    zero=target.abs()
    # Preserve all predictions per patch and move them to different rays.
    shift=pred.roll(19,2)
    stats=(torch.ones_like(zero),positive,negative,permit,positive&permit,negative&permit,
           ~permit,negative&~permit,pred>.045,pred<-.045,zero,(target-pred).abs(),
           (target-shift).abs(),target,pred,target*permit,target*~permit)
    features=torch.stack([v.double()for v in stats],-1)
    value=(features*trusted[...,None,None]).sum((0,1,2))
    # Full proposal versus routed version in the same geometric linearization.
    active=base+out["step"]
    groups=[]
    for change in (base,options[...,-1,:],active):
        depth,opacity=change.unbind(-1)
        good=(opacity>=.5)&((depth-z).abs()<=.10)&trusted
        missing=(opacity<.5)&trusted
        near=(opacity>=.5)&(depth<z-.1)&trusted
        if not groups:
            original=good
        groups.extend([good.sum(),missing.sum(),near.sum(),(original&~good).sum(),(~original&good).sum()])
    return value,torch.stack(groups)


@torch.inference_mode()
def evaluate(k,j):
    net,h=restore(k,j)
    columns=[f"{a}_{t}"for a in ("initial","proposal","route")for t in ("ok10","miss","near","harm","fix")]
    rows=[]
    for s in base.VALID:
        for v in base.VERSIONS:
            checks=[]
            repairs=[]
            for i in range(18):
                for tile in range(3):
                    b,y=data.window(s,v,i,tile)
                    with torch.autocast("cuda",dtype=torch.bfloat16):
                        result=net(b)
                    evidence,actual=diagnostics(result,y)
                    checks.append(evidence)
                    repairs.append(actual)
            totals=torch.stack(checks).sum(0)
            assert totals.isfinite().all()
            effects=dict(zip(columns,torch.stack(repairs).sum(0).tolist(),strict=True))
            for role,values in zip(ROLES,totals.tolist(),strict=True):
                record={key:int(x)if n<10 else x for n,(key,x)in enumerate(zip(STAT,values,strict=True))}
                rows.append(dict(seed=j,kind=k,model=h,scene=s,variant=v,role=role,**record,**effects))
            print(j,k,s,v,len(rows),flush=True)
    emit.save(f"counter_values_{j}_{k}",rows)


if __name__=="__main__":
    base.setup()
    j=int(sys.argv[1])
    assert j in SEEDS
    if len(sys.argv)>2:
        k=sys.argv[2]
        assert k in ACTORS
        torch.cuda.set_per_process_memory_fraction(.042)
        evaluate(k,j)
    else:
        verify_group(ROOT,f"countervalue_{j}",len(ACTORS))
        tag=f"counter_values_{j}"
        tasks={k:(set(),"v7_counter_values",[str(j),k],[f"results/{tag}_{k}.csv"])for k in ACTORS}
        run(tag,tasks,2)
        emit.save(tag,[r for k in ACTORS for r in read(ROOT/f"results/{tag}_{k}.csv")])
