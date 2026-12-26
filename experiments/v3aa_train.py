"""Learn on full persistent maps, then collect a second pass with the frozen first policy."""
from pathlib import Path
from hashlib import sha256
from copy import deepcopy
import os
import sys
import time
import gzip
from statistics import mean

import numpy as np
import cv2
import torch

from experiments.v3w_data import BASE,load,read,publish,digest
from experiments.v3w_learn import params_hash
from experiments.v3z_protocol import TRAIN,DEV,real_edges
from experiments.v3z_train import SEEDS,signature as version0
from splatgain.v3z_actions import sensor,propose,emit,STEP
from splatgain.v3z_guard import evidence,cost,mm
from splatgain.v3z_schur import choice,ITERS,BUDGET
from splatgain.v3aa_interaction import Interaction,write,local_model,resolve
from splatgain.v3w_field import readout

ROOT = BASE/"persistent"
PUB = Path(__file__).resolve().parents[1]/"results/v3aa"
KINDS = ("signed","plain","pool","external","fixed")
PER = 72
STAGES = 2
COUNT = PER*len(TRAIN)*STAGES
LOOK = (1,3,9)


def signature():
    module = Path(__file__).resolve()
    impl = module.parents[1]/"src/splatgain"
    paths = [module]+[impl/q for q in ("v3z_guard.py","v3aa_interaction.py")]
    return sha256((version0()+"".join(digest(x) for x in paths)).encode()).hexdigest()


def analytic(prop,S,t,mode):
    G = prop[0][None].double()
    if mode=="direct":
        p,ctx = local_model(G,None,S,t)
        x,a,_ = resolve(p,ctx)
    elif mode=="sensor":
        x = torch.linalg.solve(S,t[...,None])[...,0]
        from splatgain.v3z_schur import system
        p = system(G)
        v = p["d"]-mm(p["U"],x).view_as(p["d"])
        mask = choice(dict(s=v,diag=p["L"].diagonal(dim1=-1,dim2=-2)),BUDGET)
        a = torch.zeros_like(v)
        for _ in range(ITERS):
            a = (a-(mm(p["L"],a)-v)/p["major"]).clamp(0.,1.)*mask
    else:
        raise ValueError("unknown analytic provider")
    return dict(x=x,a=a[0].float())


def initialize(data):
    state = sensor(data,0,data.T.new_empty((0,14)),data.T[0])
    return emit(state,state.pose,state.depth.new_ones(len(state.index)))


@torch.no_grad()
def commit(state,P,response,S,t):
    g,T,x = write(state,P,response)
    actual = (x.double()/x.new_tensor(STEP,dtype=torch.double))[None]
    gap = (cost(S,t,actual)/(1.+(actual*t).abs().sum(-1)))[0]
    assert (gap<=2.e-6).item() and torch.isfinite(T).all()
    assert 0<=len(g)-len(state.field)<=25*BUDGET
    assert ((response["a"]>0).sum(0)<=BUDGET).all()
    return g,T,float(gap)


def risk(data,i,state,P,S,t,model):
    response = model(P,S,t)
    g,T,x = write(state,P,response,dense=True)
    idx = [i+j for j in LOOK]
    truth = data.depth[idx]
    valid = data.valid[idx].float()
    edge = real_edges(data,idx).float()
    # Never pass a target, candidate label or motion capture into the model.
    rgb,z,a = readout(g,data.T[idx],data.K,160,120)
    with torch.no_grad():
        _,old,alpha = readout(state.field,data.T[idx],data.K,160,120)
    def photo(v):
        return ((v-data.rgb[idx]).square()+.002**2).sqrt().mean(-1)
    def geometric(pred,opacity):
        hit = torch.sigmoid((opacity.flatten(1)-.5)/.070)
        err = ((pred.flatten(1)-truth).square()+.002**2).sqrt()
        ok = hit*torch.sigmoid((.10-err)/.02)
        fine = hit*torch.sigmoid((.02-err)/.008)
        loss = hit*err.clamp_max(.6)+.6*(1.-hit)+.18*(1-ok)+.045*(1.-fine)
        return loss,ok,fine,hit
    def avg(v):
        v = (valid*v).sum(1)/valid.sum(1).clamp_min(1.)
        return (v[0]+v[1]+1.5*v[2])/3.5
    new,h,fine,hit = geometric(z,a)
    prev,base_ok,_,_ = geometric(old,alpha)
    damage = (new-prev).relu()
    photometric = photo(rgb.flatten(1,2))
    # Use the full complement of previously correct pixels, including unseen regions.
    value = avg((new+.45*damage)*(1.+1.2*edge)+.25*photometric)
    reg = response["weights"].square().mean()+.25*response["first"].square().mean()
    loss = value + .00008*reg
    audit = torch.stack([avg(new),avg(prev),avg(h),avg(base_ok),avg(fine),avg(hit),avg(damage),
                         avg(photometric),response["bias_rms"],response["link_l1"].float(),
                         response["a"].sum(),x.norm()])
    return loss,audit.detach()


def snapshot(kind,k,label,model,d):
    path = d/(label+".pt")
    tmp = d/(label+".part")
    torch.save(model.state_dict(),tmp)
    os.replace(tmp,path)
    return digest(path)


def restore(kind,k,device="cuda"):
    d = ROOT/"fit"/f"{kind}_{k}"
    h, = read(d/"receipt.csv")
    assert h["model"]==digest(d/"final.pt") and h["code"]==signature()
    assert h["curve"]==digest(d/"steps.csv") and h["rollouts"]==digest(d/"streams.csv")
    assert h["kind"]==kind and int(h["seed"])==k and int(h["steps"])==COUNT
    net = Interaction("signed" if kind=="fixed" else kind)
    net.load_state_dict(torch.load(d/"final.pt",weights_only=True,map_location="cpu",mmap=True))
    return net.eval().to(device),h


def train(kind,k,streams,smoke=False):
    if kind not in KINDS or k not in SEEDS or tuple(streams)!=TRAIN:
        raise ValueError("unregistered training setup")
    d = ROOT/"fit"/f"{kind}_{k}"
    if not smoke:
        d.mkdir(parents=True,exist_ok=True)
        if (d/"receipt.csv").exists():
            restore(kind,k,"cpu")
            return
    torch.manual_seed(k)
    model = Interaction("signed" if kind=="fixed" else kind)
    initial = params_hash(model)
    model.cuda().train()
    opt = torch.optim.AdamW(model.parameters(),lr=5.e-5,weight_decay=.01,fused=True)
    torch.cuda.reset_peak_memory_stats()
    traces,rollouts,schedule = [],[],sha256()
    start = time.monotonic()
    for epoch in range(STAGES):
        behavior = None if not epoch or kind=="fixed" else deepcopy(model).eval().requires_grad_(False)
        frozen = "sensor" if behavior is None else params_hash(behavior)
        for s in np.random.default_rng(10000*epoch+k).permutation(TRAIN):
            data,source = streams[s]
            selected = np.linspace(8,len(data.T)-max(LOOK)-1,PER,dtype=int)
            assert len(set(selected))==PER and min(selected)>0
            schedule.update(str(s).encode()+selected.astype("<i4").tobytes())
            h,checksum = sha256(),sha256()
            g = initialize(data)
            positions = []
            for i in range(1,len(data.T)):
                with torch.no_grad():
                    state = sensor(data,i,g,data.T[i])
                    P = propose(state)
                    S,t = evidence(data,i)
                    actor = (analytic(P,S,t,"sensor") if behavior is None else behavior(P,S,t))
                    # The action used for the continuing map is frozen before opening the labels.
                    continued,T,delta = commit(state,P,actor,S,t)
                    h.update(T.cpu().numpy().tobytes()+np.int64(len(continued)).tobytes())
                if i in selected:
                    step = len(traces)+1
                    lr = 5.e-5*min(1.,step/20.)*(.2+.8*np.cos(.5*np.pi*step/COUNT)**2)
                    opt.param_groups[0]["lr"] = lr
                    opt.zero_grad(set_to_none=True)
                    value,metrics = risk(data,i,state,P,S,t,model)
                    assert value.isfinite() and metrics.isfinite().all()
                    value.backward()
                    norm = torch.nn.utils.clip_grad_norm_(model.parameters(),.5,error_if_nonfinite=True)
                    if smoke:
                        assert model.feedback[0].weight.grad.norm()>0 and norm>0
                    opt.step()
                    log = dict(epoch=epoch+1,step=step,scene=s,write=i,prefix_points=len(g),lr=lr,
                         loss=float(value.detach()),grad=float(norm),
                         **dict(zip(("new","old","ok","old_ok","fine","hit","damage","color","bias_rms",
                                     "link","mass","move"),metrics.tolist(),strict=True)))
                    traces.append(log)
                    if step%12==0 or step==1 or smoke:
                        print(kind,k,step,log,torch.cuda.max_memory_allocated(),flush=True)
                    if smoke and step==4:
                        assert initial!=params_hash(model)
                        print("smoke complete",time.monotonic()-start,flush=True)
                        return
                g = continued
            assert torch.isfinite(g).all()
            checksum.update(g.cpu().numpy().tobytes())
            rollouts.append(dict(epoch=epoch+1,scene=s,writes=len(data.T),track=source["track"],sensor=source["sensor"],
                       behavior=frozen,stream=h.hexdigest(),field=checksum.hexdigest(),points=len(g)))
            print("rollout",kind,k,epoch+1,s,len(g),flush=True)
            del g
        if behavior is not None:
            assert params_hash(behavior)==frozen
        if epoch==0:
            stage1 = snapshot(kind,k,"first",model,d)
        del behavior
    assert len(traces)==COUNT and all(torch.isfinite(p).all() for p in model.parameters())
    elapsed = time.monotonic()-start
    summary = snapshot(kind,k,"final",model,d)
    publish(d,"steps",traces)
    publish(d,"streams",rollouts)
    r = dict(kind=kind,seed=k,steps=len(traces),initial=initial,schedule=schedule.hexdigest(),code=signature(),
             model=summary,stage1=stage1,rollouts=digest(d/"streams.csv"),curve=digest(d/"steps.csv"),
             seconds=elapsed,peak_allocated=torch.cuda.max_memory_allocated(),parameters=sum(p.numel() for p in model.parameters()))
    publish(d,"receipt",[r])
    print("trained",r,flush=True)


def seal():
    runs,paths = [],[]
    dst = PUB/"curves"
    dst.mkdir(parents=True,exist_ok=True)
    for k in SEEDS:
        batch = []
        for a in KINDS:
            _,r = restore(a,k,"cpu")
            d = ROOT/f"fit/{a}_{k}"
            trace = read(d/"steps.csv")
            rows = read(d/"streams.csv")
            assert len(trace)==COUNT and len(rows)==len(TRAIN)*STAGES
            assert {v["scene"] for v in trace}==set(TRAIN)
            assert len({(v["epoch"],v["scene"],v["write"]) for v in trace})==COUNT
            assert all(int(v["writes"])>=PER for v in rows)
            assert r["stage1"]==digest(d/"first.pt")
            for q in rows:
                assert (q["epoch"]=="1" or a=="fixed")==(q["behavior"]=="sensor")
                paths.append(dict(kind=a,seed=k,**q))
            f = dst/f"{a}_{k}.csv.gz"
            f.write_bytes(gzip.compress((d/"steps.csv").read_bytes(),mtime=0))
            assert sha256(gzip.decompress(f.read_bytes())).hexdigest()==r["curve"]
            batch.append(r)
        assert all(len({q[x] for q in batch})==1 for x in ("initial","schedule","parameters","code"))
        runs.extend(batch)
    for s in TRAIN:
        group = [q for q in paths if q["scene"]==s and q["epoch"]=="1"]
        assert len(group)==15 and len({q["sensor"] for q in group})==1 and len({q["track"] for q in group})==1
        print("teacher replay",s,len({v["field"] for v in group}),len({v["stream"] for v in group}),flush=True)
    publish(PUB,"models",runs)
    publish(PUB,"training_streams",paths)
    print("sealed",len(runs),sum(int(q["steps"]) for q in runs),flush=True)


if __name__=="__main__":
    cv2.setNumThreads(1)
    torch.set_num_threads(1)
    torch.cuda.set_per_process_memory_fraction(.105)
    if sys.argv[1]=="seal":
        seal()
    else:
        streams = {s:load("smooth",s) for s in TRAIN}
        if sys.argv[1]=="smoke":
            train("signed",11,streams,True)
        else:
            for seed in SEEDS:
                train(sys.argv[1],seed,streams)
