"""Equal-work continuation from a sealed 2,304-update map with no query camera access."""
import os
import sys
from time import perf_counter

import torch
from experiments.v4_queue import ROOT,run,atomic
from experiments.v4_controls import save
from experiments.v4_sources import read
from experiments.v8_store import FOLDS,gpu,init,writes,parts,pack,store,reopen
from experiments.v8_horizon import ACTIONS
from experiments.v8_optimize import schedule,serialize,read as draw
from splatgain.v8_clock import LocalAdam,adjust
from splatgain.v8_rangefit import Geometry,sight,distribution

MODES=("base","range","turn","band","fixed","wide")
STEPS=(192,768,2304)
ARMS=tuple("extra"+str(v)for v in STEPS)
DEST=ROOT/"rangefit"


def initial(n):
    home=ROOT/"horizon/small_pose"/n
    return dict(reopen(home,ACTIONS))["n2304"]


def fit(n,mode,steps=STEPS,publish=True):
    if publish:
        assert steps==STEPS
    assert n in FOLDS and mode in MODES
    init()
    tic=perf_counter()
    base=initial(n)
    t,k,z,rgb,labels=writes(n,"dense")
    K=gpu([[k[0],0,k[2]+.5],[0,k[1],k[3]+.5],[0,0,1]])
    clouds=[]
    for g in parts(base):
        field=gpu(g)
        clouds.append(Geometry(field,sight(field,t,labels),mode))
    V=torch.linalg.inv(t)
    poses=torch.nn.Parameter(V.new_zeros((len(V),6)),requires_grad=mode!="fixed")
    correction=LocalAdam([poses],lr=.04)
    blocks=[m.change for m in clouds]
    optimizer=torch.optim.Adam(blocks,lr=.004,eps=1.e-10,fused=True)
    sequence=schedule(len(V),steps[-1],3,seed=2717)
    out=DEST/mode/n
    if publish:
        out.mkdir(parents=True,exist_ok=False)
    torch.cuda.synchronize()
    start=perf_counter()
    data,history,ledger=[],[],[]
    overhead=0.
    for step,ids in enumerate(sequence,1):
        if step in (769,1537):
            optimizer.param_groups[0]["lr"]*=.5
            correction.lr*=.5
        i=gpu(ids,torch.long)
        optimizer.zero_grad(set_to_none=True)
        correction.zero_grad()
        p=poses[i]
        if mode=="wide":
            adjusted=adjust(V[i],p)
            # Apply the same bounded local twist twice. Consecutive poses from
            # different traversals are never tied by the temporal penalty.
            adjusted=adjust(adjusted,p)
        else:
            adjusted=adjust(V[i],p)if poses.requires_grad else V[i]
        old,new=(draw(m(),adjusted,K)for m in clouds)
        loss,geo,photo=distribution(old,new,z[i].float()*.001,rgb[i].float()/255.,
                                    mode in ("band","fixed","wide"))
        loss=loss+sum(.00075*q[:,:10].square().mean()+.00035*q[:,10:].square().mean()for q in blocks)
        if poses.requires_grad:
            loss=loss+.005*p.square().mean()
        if mode=="wide":
            prev=(i-1).clamp_min(0)
            same=(labels[i]==labels[prev]).float()
            loss=loss+.008*((poses[prev]-p).square().mean(1)*same).mean()
        loss.backward()
        if step==1:
            assert all(g.grad.norm()>0 for g in blocks)
            if mode not in ("base","range"):
                assert any(g.grad[:,10:].norm()>0 for g in blocks)
        if poses.requires_grad:
            correction.step()
        optimizer.step()
        data.append(torch.stack((geo,photo)))
        if step not in steps:
            continue
        torch.cuda.synchronize()
        now=perf_counter()
        with torch.no_grad():
            block=torch.stack(data)
            assert torch.isfinite(block).all() and torch.isfinite(poses).all()
            values=[m()for m in clouds]
            diff=torch.cat([(g[:,:3]-m.base[:,:3]).norm(dim=1)for g,m in zip(values,clouds,strict=True)])
            film=[g.cpu().numpy()for g in values]
            raw=serialize(base,film) if mode in ("base","range")else pack(*film)
            assert len(base)==len(raw)
            v=adjust(V,poses)
            if mode=="wide":
                v=adjust(v,poses)
            delta=v@t
            shift=delta[:,:3,3].norm(dim=1)
            angle=(.012*poses[:,:3].tanh()).norm(dim=1)*(2 if mode=="wide"else 1)
            if mode=="fixed":
                shift.zero_()
            g,p=block.mean(0).tolist()
            if publish:
                ledger.append(store(out,"extra"+str(step),raw,len(base)))
            rec=dict(fold=n,mode=mode,step=step,observations=len(t),geo=g,photo=p,
                     moved_85mm=int((diff>.085).sum()),max_m=float(diff.max()),
                     input_s=start-tic,fit_s=now-start-overhead,rms_m=float(shift.square().mean().sqrt()),
                     rms_rad=float(angle.square().mean().sqrt()),peak=torch.cuda.max_memory_allocated())
            print(rec,flush=True)
            history.append(rec)
            data.clear()
            overhead+=perf_counter()-now
    if publish:
        checkpoint=out/"last.pt"
        torch.save(dict(step=steps[-1],mode=mode,changes=[v.detach()for v in blocks],
                        optimizer=optimizer.state_dict(),pose=poses.detach(),pose_state=correction.state,
                        camera_lr=correction.lr,seed=2717),checkpoint)
        actual=torch.load(checkpoint,map_location="cpu",weights_only=True)
        assert actual["step"]==steps[-1] and all(int(v["step"])==steps[-1]
                                  for v in actual["optimizer"]["state"].values())
        assert all(torch.equal(q.detach().cpu(),saved)for q,saved in zip(blocks,actual["changes"],strict=True))
        assert torch.equal(actual["pose"],poses.detach().cpu())
        atomic(out/"sealed.json",ledger)
        save(f"rangefit_{mode}_{n}",history)


def grade(n,mode,camera):
    from experiments.v8_grade import evaluate
    init()
    fields={"start":initial(n),**dict(reopen(DEST/mode/n,ARMS))}
    details,rows=evaluate(n,fields,camera,[(k,"mix_rgb")for k in fields])
    before,=[r for r in read(ROOT/"results/horizon_quality.csv")if r["camera"]==camera and
             r["fold"]==n and r["method"]=="small_pose"and r["arm"]=="n2304_mix_rgb"]
    entry,=[v for v in rows if v["arm"]=="start_mix_rgb"]
    for col in ("ok10","ok2","miss","close","distant","valid","sse"):
        assert int(before[col])==int(entry[col])
    for tag,values in (("bands",details),("quality",rows)):
        save(f"rangefit_{mode}_{n}_{camera}_{tag}",[dict(method=mode,**v)for v in values])


def queue():
    jobs={}
    for mode in MODES:
        for n in FOLDS:
            outputs=[f"rangefit/{mode}/{n}/{k}.bin"for k in ARMS]
            jobs[mode+"_"+n]=(set(),"v8_rangefit",["fit",n,mode],outputs+[
                 f"rangefit/{mode}/{n}/sealed.json",f"rangefit/{mode}/{n}/last.pt",f"results/rangefit_{mode}_{n}.csv"])
    writing=set(jobs)
    suffix=[]
    for k in MODES:
        for n in FOLDS:
            for cam in ("x1","previous"):
                name=f"{k}_{n}_{cam}"
                suffix.append(name)
                jobs["read_"+name]=(writing,"v8_rangefit",["grade",n,k,cam],[
                    f"results/rangefit_{name}_bands.csv",f"results/rangefit_{name}_quality.csv"])
    run("rangefit",jobs,6)
    save("rangefit_cost",[r for k in MODES for n in FOLDS for r in read(ROOT/f"results/rangefit_{k}_{n}.csv")])
    for tag in ("bands","quality"):
        save("rangefit_"+tag,[r for name in suffix for r in read(ROOT/f"results/rangefit_{name}_{tag}.csv")])


if __name__=="__main__":
    os.umask(0o077)
    if not sys.argv[1:]:
        queue()
    elif sys.argv[1]=="fit":
        fit(*sys.argv[2:])
    elif sys.argv[1]=="grade":
        grade(*sys.argv[2:])
    else:
        raise ValueError("unknown phase")
