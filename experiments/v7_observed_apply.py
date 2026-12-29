"""Separated L interventions on the four calibration objects. Do all three decisions repair the actual map?"""
import os
import sys
import torch
from experiments.v7_aperture_packet import sensors,VALID
from experiments.v7_aperture_data import capture,perturb,divergence,decomposition
from experiments.v7_aperture_fit import stored
from experiments.v7_observed_field import restore,infer,augment,observation
from experiments.v7_observed_grid import ACTORS
from experiments.v7_map import ROOT,setup,emit,run,read
from experiments.v5_summary import verify_group
from splatgain.v7_aperture_action import retire,shift,birth
from splatgain.v7_aperture import coefficients
from splatgain.v7_aperture_net import labels
from splatgain.v5_wire import encode,decode

VERSIONS=("motion","mixed")
NAMES=("before","camera","old","pose_old","new","pose_new","old_new","joint","relative","alignment")


def previous(s,name,g,U,k,size):
    sample=stored(s,"rays")
    px=sample["px"].cuda()
    layers=sample["levels"].cuda()
    reference=stored(s,name)
    rec=coefficients(g,k,U,size,px,layers,addresses=True)
    # Recover the column addresses in the same optical calculation; allow no silent feature replacement.
    diff={}
    for key in ("render","previous","camera","insert","trust"):
        x=rec[key].cpu()
        y=reference[key]
        diff[key+"_residual"]=float((x.to(y.dtype).float()-y.float()).abs().max())
        diff[key+"_changed"]=int((x.to(y.dtype)!=y).sum())
    assert diff["render_residual"]<.001 and diff["trust_changed"]==0
    b={a:u.cuda()for a,u in sample.items()}
    b.update({a:u.cuda()for a,u in reference.items()})
    # Use the recovered columns together with their own IDs. This preserves the map
    # when a near tie interchanges two columns in the atomic support accumulation.
    b.update(previous=rec["previous"].half(),addresses=rec["addresses"])
    return augment(b,observation(s,name)),diff


def map_packet(g):
    raw=encode(g.cpu().numpy())
    return torch.tensor(decode(raw),device=g.device)


def evaluate(field,k,cameras,sz,px):
    q=map_packet(field)
    return capture(q,k,cameras,sz,px)


def apply(g,b,out,k,U,size):
    h,w=size
    Q=shift(U,out["pose"])
    old=retire(g,b,out)
    delta=birth(b,out,k,Q,h,w)
    unchanged=birth(b,out,k,U,h,w)
    rows=[]
    for index in range(8):
        M=Q if index&1 else U
        field=old if index&2 else g
        if index&4:
            field=torch.cat([field,delta if index&1 else unchanged])
        rows.append((evaluate(field,k,M,size,b["px"]),len(field)))
    for key in ("links","correction"):
        X=shift(U,b[key][:,:6].float())
        rows.append((evaluate(g,k,X,size,b["px"]),len(g)))
    return rows


def counts(rows,target,clean,v):
    truth=target["y"].float()
    good=(truth>=.3)&(truth<=8.)
    valid,mask=labels(target,v)
    use=[mask&(valid==t)for t in range(4)]
    def status(record):
        z=record[...,3]
        found=record[...,4]>=.5
        return good&found&((z-truth).abs()<=.10)
    initial=status(rows[0][0])
    costs=[]
    result=[]
    for index,(x,n)in enumerate(rows):
        quality=divergence(x,clean)
        costs.append(quality)
        current=status(x)
        ghost=good&(x[...,4]>=.5)&(x[...,3]<truth-.10)
        miss=good&(x[...,4]<.50)
        result.append(dict(arm=NAMES[index],points=n,valid=int(good.sum()),ok10=int(current.sum()),
                    harm=int((initial&~current).sum()),gain=int((current&~initial).sum()),
                    near=int(ghost.sum()),miss=int(miss.sum()),loss=float(quality.double().sum()),
                    **{f"region{i}":float(quality[select].double().sum())for i,select in enumerate(use)}))
    effect=decomposition(torch.stack(costs[:8]))
    split={}
    for i in range(3):
        action=effect[...,i]
        split[f"full{i}"]=float(action.double().sum())
        for j in range(4):
            split[f"act{i}_region{j}"]=float(action[use[j]].double().sum())
    return result,split


@torch.inference_mode()
def test(s,v,j):
    if s not in VALID or v not in VERSIONS:
        raise ValueError("controlled development only")
    setup()
    torch.cuda.set_per_process_memory_fraction(.071)
    d,rgb,k,T,clean,*_=sensors(s)
    U,old,keep,move=perturb(s,T,clean)
    field=old[keep]if v=="mixed"else clean
    b,delta=previous(s,v,field,U,k,d.shape[-2:])
    # All predictions are fixed before any reference is read.
    proposals=[]
    for actor in ACTORS:
        net,h=restore(actor,j)
        proposals.append((actor,h,infer(net,b)))
        del net
    truth={k:u.cuda()for k,u in stored(s,"target").items()}
    source=evaluate(clean,k,T,d.shape[-2:],b["px"])
    table=[]
    summary=[]
    for name,h,out in proposals:
        turns=apply(field,b,out,k,U,d.shape[-2:])
        records,allocation=counts(turns,truth,source,v)
        base=dict(scene=s,variant=v,seed=j,kind=name,model=h)
        report=[dict(**base,**record)for record in records]
        table.extend(report)
        summary.append(dict(**base,**delta,**allocation))
        print(s,v,j,name,records[0]["loss"],records[7]["loss"],flush=True)
    emit.save(f"observed_apply_{j}_{s}_{v}",table)
    emit.save(f"observed_share_{j}_{s}_{v}",summary)


if __name__=="__main__":
    os.umask(0o077)
    torch.set_num_threads(1)
    j=int(sys.argv[1])
    if len(sys.argv)>2:
        test(sys.argv[2],sys.argv[3],j)
    else:
        verify_group(ROOT,f"observed_fit_{j}",5)
        tasks={s+"_"+v:(set(),"v7_observed_apply",[str(j),s,v],
              [f"results/observed_{key}_{j}_{s}_{v}.csv"for key in ("apply","share")])for s in VALID for v in VERSIONS}
        run(f"observed_apply_{j}",tasks,int(os.environ.get("SG_L_INTERVENTIONS","1")))
        for key in ("apply","share"):
            emit.save(f"observed_{key}_{j}",[q for s in VALID for v in VERSIONS
              for q in read(ROOT/f"results/observed_{key}_{j}_{s}_{v}.csv")])
