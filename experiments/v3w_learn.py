"""Learn multi-source precisions through the shared solve and actual Gaussian compositing.

The target frames are later sensor images of training sequences only. No query
frames, trajectory truth, developed-scene masks, or external map outputs enter.
"""
from pathlib import Path
from hashlib import sha256
import time
import os
import sys
import json
import gzip
import torch
import torch.nn.functional as F
import numpy as np
import cv2

from experiments.v3w_data import load, MAIN, PUB, digest, read, publish, directory
from experiments.v3w_optics import optical_width
from splatgain.v3w_solve import RaySolver
from splatgain.v3w_field import encode, deposit, update, readout, orient, admission
from splatgain.v3w_dense import transform

TRAIN = ("2_xyz","2_desk","3_long_office_household")
KINDS = ("attention","pool","external")
SEEDS = (11,29,47)
LENGTH = 6
STRIDE = 2
EPOCHS = 2
PER_STREAM = 72


def plan(scenes):
    if tuple(scenes) != TRAIN:
        raise ValueError("only frozen training streams are allowed")
    return [(s,int(i)) for s in TRAIN for i in np.linspace(
            LENGTH+6,len(scenes[s].T)-4,PER_STREAM,dtype=int)]


def params_hash(model):
    h = sha256()
    for k,t in model.named_parameters():
        h.update(k.encode()+t.detach().cpu().numpy().tobytes())
    return h.hexdigest()


def code():
    p = Path(__file__).resolve()
    files = [p, p.with_name("v3w_data.py"),p.with_name("v3w_optics.py")]
    files += [p.parents[1]/"src/splatgain"/name for name in ("v3w_solve.py","v3w_dense.py","v3w_field.py")]
    return sha256("".join(digest(f) for f in files).encode()).hexdigest()


@torch.no_grad()
def exposure(root, ii, allowed, *, stride=STRIDE):
    """For a common ray layout, estimate the projected area already covered by other shots."""
    index, slots = admission(ii,stride)
    n,d = index.shape
    j = torch.arange(n,device=ii.device)[:,None]
    T = root.T[ii]
    xyz = root.xyz[ii][j,index]
    world = transform(xyz,T)
    normal = root.normal[ii][j,index] @ T[:,:3,:3].transpose(1,2)
    proxy = xyz[...,2].clamp_min(.1) / torch.sqrt(root.K[0,0]*root.K[1,1])
    refs = root.T[allowed]
    ray = world[:,None,:,:] - refs[:,:,None,:3,3]
    p = ray @ refs[:,:,:3,:3]
    z = p[...,2].clamp_min(.1)
    x,y = (p[...,:2]/z[...,None]*root.K.diagonal()[:2]+root.K[:2,2]).round().long().unbind(-1)
    use = (x>=0)&(y>=0)&(x<160)&(y<120)&(p[...,2]>.1)
    address = allowed[:,:,None]*19200+(y*160+x).clamp(0,19199)
    measured = root.depth.flatten()[address]
    use &= measured>=.3
    tol = (.025+.008*z.square()).clamp_max(.15)
    delta = (measured-z)/tol
    vote = use*(delta.abs()<2.5)*torch.exp(-.5*delta.square())
    facing = ((ray*normal[:,None]).sum(-1)/z).abs().clamp_max(1.6)
    density = (vote*facing*(root.K[0,0]*proxy[:,None]/z).square()).sum(1)
    reference = optical_width(torch.full_like(proxy,.72),density,stride)
    return reference/(.66*stride), density, slots


def change_scale(g, factor):
    return torch.cat((g[...,:7],g[...,7:10]*factor[...,None],g[...,10:]),-1)


def local_field(data, t, model):
    """All model-dependent inputs end at t. t+1 and t+3 are later supervision."""
    if not LENGTH-1 <= t < len(data.T)-3:
        raise ValueError("missing source or target")
    lo = t-LENGTH+1
    ii = torch.arange(lo,t+1,device=data.T.device)
    scale,_,_ = exposure(data,ii,ii[None].expand(len(ii),-1))
    p = encode(data,ii,STRIDE,model)
    # Earlier rows outside the materialized window can support a new point but are not written into it.
    src = p["prior"] - lo*19200
    inside = src>=0
    m = dict(prior=src.clamp_min(0),share=p["share"]*inside,shift=p["shift"])
    evidence = deposit(m,None,len(ii)*19200)
    base = change_scale(p["gaussian"],scale)
    field = update(base,p["uid"]-lo*19200,evidence)[p["keep"]]
    return field,p["twist"]


def loss(data,t,model):
    g,twist = local_field(data,t,model)
    keys = [t+1,t+3]
    rgb,depth,alpha = readout(g,data.T[keys],data.K,160,120)
    color = rgb.reshape(2,-1,3)
    z = depth.flatten(1)
    a = alpha.flatten(1).clamp(0.,1.)
    gt = data.depth[keys]
    valid = data.valid[keys].float()
    edge = data.edge[keys]
    diff = torch.sqrt((z-gt).square()+.003**2)
    # Penalize transparent misses as well as visible errors, with a smooth 10 cm surrogate.
    hit = torch.sigmoid((a-.50)/.075)
    ok = hit*torch.sigmoid((.10-diff)/.025)
    geo = hit*diff.clamp_max(.5)+.5*(1-hit)
    photo = torch.sqrt((color-data.rgb[keys]).square()+.002**2).mean(-1)
    def mean(x):
        return (valid*x).sum()/valid.sum().clamp_min(1.)
    value = mean((geo+.10*(1.-ok))*(1.+.6*edge)) + .34*mean(photo)
    penalty = .003*((twist[:,:3]/.02).square().mean()+(twist[:,3:]/.01).square().mean())
    return value+penalty,torch.stack([mean(ok),mean(geo),mean(photo),mean(hit)]).detach()


def train(kind,seed,scenes,smoke=False):
    if kind not in KINDS or seed not in SEEDS:
        raise ValueError("unregistered variant")
    dst = MAIN/"fit"/f"{kind}_{seed}"
    if not smoke:
        dst.mkdir(exist_ok=True,parents=True)
        if (dst/"receipt.csv").exists():
            restore(kind,seed,"cpu")
            return
    torch.manual_seed(seed)
    model = RaySolver(kind)
    initial = params_hash(model)
    model.train().cuda()
    opt = torch.optim.AdamW(model.parameters(),lr=4.e-5,weight_decay=.01,fused=True)
    torch.cuda.reset_peak_memory_stats()
    jobs = plan(scenes)
    assert len(set(jobs)) == 3*PER_STREAM
    generator = torch.Generator().manual_seed(seed)
    log, schedule = [],sha256()
    start = time.monotonic()
    for epoch in range(EPOCHS):
        order = torch.randperm(len(jobs),generator=generator)
        schedule.update(order.numpy().tobytes())
        for index in order.tolist():
            s,t = jobs[index]
            step = len(log)+1
            lr = 4.e-5*min(1.,step/24.)*(.2+.8*np.cos(np.pi/2.*step/(EPOCHS*len(jobs)))**2)
            for group in opt.param_groups:
                group["lr"] = lr
            opt.zero_grad(set_to_none=True)
            cost, audit = loss(scenes[s],t,model)
            if not cost.isfinite():
                raise FloatingPointError((s,t,"nonfinite loss"))
            cost.backward()
            grad = torch.nn.utils.clip_grad_norm_(model.parameters(),.5,error_if_nonfinite=True)
            opt.step()
            record = dict(step=step,scene=s,end=t,epoch=epoch+1,lr=lr,cost=float(cost.detach()),grad=float(grad),
                          **dict(zip(("soft_ok","capped","color","hit"),audit.tolist(),strict=True)))
            log.append(record)
            if step==1 or step%36==0 or smoke:
                print(kind,seed,record,torch.cuda.max_memory_allocated(),flush=True)
            if smoke and step==3:
                assert all(torch.isfinite(p).all() for p in model.parameters())
                print("pilot",initial,params_hash(model),time.monotonic()-start,flush=True)
                return
    elapsed = time.monotonic()-start
    assert len(log)==EPOCHS*len(jobs)
    assert all(torch.isfinite(p).all() for p in model.parameters())
    torch.save(model.state_dict(),dst/"stage.pt")
    os.replace(dst/"stage.pt",dst/"model.pt")
    publish(dst,"steps",log)
    record = dict(kind=kind,seed=seed,initial=initial,order=schedule.hexdigest(),code=code(),
                parameters=sum(p.numel() for p in model.parameters()),steps=len(log),seconds=elapsed,
                peak_bytes=torch.cuda.max_memory_allocated(),filesha=digest(dst/"model.pt"),
                trace=digest(dst/"steps.csv"))
    publish(dst,"receipt",[record])
    print("trained",record,flush=True)


def restore(kind,seed,device="cuda"):
    d = MAIN/"fit"/f"{kind}_{seed}"
    r, = read(d/"receipt.csv")
    assert r["code"]==code() and r["filesha"]==digest(d/"model.pt")
    net = RaySolver(kind)
    net.load_state_dict(torch.load(d/"model.pt",weights_only=True,mmap=True,map_location="cpu"))
    return net.eval().to(device),r


def seal():
    records = []
    folder = PUB/"curves"
    folder.mkdir(exist_ok=True)
    for seed in SEEDS:
        init,order = set(),set()
        for kind in KINDS:
            _,r = restore(kind,seed,"cpu")
            d = MAIN/"fit"/f"{kind}_{seed}"
            assert r["trace"]==digest(d/"steps.csv")
            step = read(d/"steps.csv")
            assert len(step)==int(r["steps"])==EPOCHS*PER_STREAM*3
            assert set(a["scene"] for a in step)==set(TRAIN)
            assert len({(a["scene"],a["end"]) for a in step})==PER_STREAM*3
            init.add(r["initial"])
            order.add(r["order"])
            records.append(r)
            destination = folder/f"{kind}_{seed}.csv.gz"
            destination.write_bytes(gzip.compress((d/"steps.csv").read_bytes(),mtime=0))
            assert sha256(gzip.decompress(destination.read_bytes())).hexdigest()==r["trace"]
        assert len(init)==len(order)==1
    assert len(set(r["parameters"] for r in records))==1
    publish(PUB,"models",records)


if __name__=="__main__":
    cv2.setNumThreads(1)
    torch.set_num_threads(1)
    torch.cuda.set_per_process_memory_fraction(.072)
    if sys.argv[1]=="seal":
        seal()
    else:
        fit = {s:load("original",s)[0] for s in TRAIN}
        if sys.argv[1]=="smoke":
            train("attention",11,fit,True)
        else:
            for k in SEEDS:
                train(sys.argv[1],k,fit)
