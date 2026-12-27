"""A candidate-identical comparison on three pose inputs and all four development scenes."""
from contextlib import contextmanager
from pathlib import Path
from unittest.mock import patch
from hashlib import sha256
import os
import sys
import time
import cv2
import torch

from experiments import v3aq_delivery as old
from experiments.v3bl_fit import ROOT as BASE,OUT,RAYS,KINDS,SEEDS,restore,read,digest,publish
from experiments.v3bk_tracks import ROOT as CAMERA
from experiments.v3au_fit import restore as earlier
from experiments.v3au_inputs import ray_table
from splatgain.v3au_rays import packet
from splatgain.v3bl_contact import form,commit
from splatgain.v3bl_revision import SWITCH,analytic
from splatgain.v3ah_choices import options

ROOT=BASE/"bound"
TRACKS=dict(**old.TRACKS,pinhole=CAMERA/"pinhole")
PHYSICS=("base","sequential","finite","untrained","untrained_fixed","untrained_profile","untrained_optical")
PREVIOUS=("ray_joint","ray_outside","prior_outside")
LEARNING=(*KINDS,*SWITCH,*PREVIOUS)
ARMS=PHYSICS+tuple(f"{x}_{s}" for s in SEEDS for x in LEARNING)
assert len(ARMS)==67


def cases():
    for name in PHYSICS:
        yield name,0,name
    for k in SEEDS:
        for name in LEARNING:
            yield name,k,f"{name}_{k}"


def architecture(a):
    return {"prior_outside":"v3ah","ray_joint":"v3au","ray_outside":"v3au"}.get(a,"v3bl")


def params():
    return {(name,q["kind"],int(q["seed"])):q["final"] for name,d in
            (("v3ah",old.TRAIN),("v3au",RAYS),("v3bl",OUT)) for q in read(d/"models.csv")}


def choose(label,seed,net,src,b,f,rays,c):
    if not seed:
        if label.startswith("untrained"):
            return analytic(b,c,rays,label.partition("_")[2] or "joint")
        return old.decide(src,b,f,label,None)
    if label=="prior_outside":
        return old.decide(src,b,f,"outside",net)
    with torch.autocast("cuda",torch.bfloat16):
        if label.startswith("ray_"):
            return net(b,f,rays,temperature=.4,hard=True,switch="outside" if label=="ray_outside" else "none")[:2]
        return net(b,f,rays,c,temperature=.4,hard=True,switch=label if label in SWITCH else "none")[:2]


def bound(which,anchor,selected,assignment):
    """Apply one specified change to the actual finite result. Never re-evaluate its logits."""
    if which=="anchor_pose":
        return anchor.anchor.clone(),assignment.clone()
    if which=="zero_pose":
        return torch.zeros_like(selected),assignment.clone()
    empty=torch.zeros_like(assignment)
    empty[:,1]=-.25
    if which=="no_return":
        return selected.clone(),empty
    if which=="fixed_pose":
        return commit(anchor,empty),assignment.clone()
    raise ValueError("unknown fixed-result contrast")


def source(path):
    q,=read(path/"verified.csv")
    raw,meta=old.ingest(path/"mav0")
    assert meta["sensor"]==q["sensor"] and meta["writes"]==int(q["writes"])
    meta["track"]=q["track"]
    return raw,meta


@torch.no_grad()
def build(mode,s):
    dest=ROOT/mode/s
    raw,meta=source(TRACKS[mode]/"external"/s)
    before=time.monotonic()
    data=old.sensors(raw)
    src=old.construct(data)
    item=old.example(data,source=src)
    b=old.Board(**item["board"])
    depth=data.depth.cpu().numpy().reshape(-1,120,160)
    ray_data=ray_table(item,depth,workers=2)
    rays=packet(ray_data,"cuda")
    c=form(data,src,b)
    f=item["features"]
    meta.update(scene=s,mode=mode,operator=digest(Path(__file__)),field=old.tensor_id(src.field),
         candidates=old.tensor_id(src.owner),features=old.tensor_id(f),support=old.tensor_id(c.direction),
         error=old.tensor_id(c.error),precision=old.tensor_id(c.precision),strength=float(c.precision.mean()),
         optical=old.tensor_id(rays.survival),incidence=old.tensor_id(rays.ray),indices=old.tensor_id(rays.tile))
    torch.cuda.synchronize()
    meta["setup_s"]=time.monotonic()-before
    records=[]
    registry=params()
    for task,seed,a in cases():
        weight=""
        net=None
        if seed:
            if task=="joint":
                learned=restore(task,seed)
            if task=="ray_joint":
                legacy=earlier("joint",seed)
            if task=="prior_outside":
                net,weight=old.restore("joint",seed)
            elif task.startswith("ray_"):
                net,weight=legacy
            elif task in SWITCH or task=="joint":
                net,weight=learned
            else:
                net,weight=restore(task,seed)
            assert weight==registry[architecture(task),task if task in KINDS else "joint",seed]
        torch.cuda.synchronize()
        start=time.monotonic()
        if task in ("fixed_pose","anchor_pose","zero_pose","no_return"):
            x,u=bound(task,c,selected,assignment)
        else:
            x,u=choose(task,seed,net,src,b,f,rays,c)
        torch.cuda.synchronize()
        mid=time.monotonic()
        committed=old.finish(src,x,u,raw,dest/a)
        torch.cuda.synchronize()
        cost=time.monotonic()-mid
        if task=="joint":
            selected=x.clone()
            assignment=u.clone()
        elif task in ("anchor_pose","fixed_pose","zero_pose"):
            assert torch.equal(u,assignment)
        elif task=="no_return":
            assert torch.equal(x,selected)
        rows=dict(**meta,**committed,method=task,seed=seed,arm=a,model=weight,decide_s=mid-start,
             refine_s=cost,posterior_norm=float((x-c.anchor).norm()),peak=torch.cuda.max_memory_allocated())
        records.append(rows)
        print(s,mode,a,committed["born"],round(committed["shift_mm"],5),flush=True)
    publish(dest,"sealed",records)


def seal():
    weights=params()
    rows=[]
    for mode in TRACKS:
        count=0
        for s in old.DEV:
            d=ROOT/mode/s
            records=read(d/"sealed.csv")
            assert tuple(r["arm"] for r in records)==ARMS
            raw,meta=source(TRACKS[mode]/"external"/s)
            assert all(len({r[k] for r in records})==1 for k in ("track","sensor","camera","field",
                    "candidates","features","points","bytes","error","precision","support","optical","incidence","indices"))
            for r in records:
                assert r["operator"]==digest(Path(__file__))
                assert all(r[k]==str(v) for k,v in meta.items())
                assert r["submitted"]==digest(d/r["arm"]/"updated.npy")
                assert r["map_id"]==digest(d/r["arm"]/"field.sg16")
                assert r["applied"]==r["optical_cameras"]
                if r["model"]:
                    a=r["method"]
                    assert r["model"]==weights[architecture(a),a if a in KINDS else "joint",int(r["seed"])]
            for seed in SEEDS:
                by={r["method"]:r for r in records if r["seed"]==str(seed)}
                assert len({by[t]["assignment"] for t in ("joint","anchor_pose","zero_pose","fixed_pose")})==1
                assert by["joint"]["applied"]==by["no_return"]["applied"]
            count+=int(records[0]["writes"])
            rows+=records
        assert count==(399 if mode=="fixed" else 418)
    assert len(rows)==804
    publish(OUT,"maps",rows)
    print("sealed",len(rows),flush=True)


def score(mode,s):
    from experiments.v3ag_maps import score_one,queries
    from experiments.v3x_export import metric,query_list
    os.chdir(old.TRACKS["fixed" if mode=="fixed" else "raw"])
    query_list.cache_clear()
    net,baseline,records=metric(),{},[]
    d=ROOT/mode/s
    ledger=[q for q in read(OUT/"maps.csv") if q["scene"]==s and q["mode"]==mode]
    assert ledger==read(d/"sealed.csv")
    with torch.inference_mode():
        samples=queries(s)
        for r in ledger:
            assert digest(d/r["arm"]/"field.sg16")==r["map_id"]
            stats=score_one(s,d/r["arm"],net,samples,baseline)
            records.append(dict(mode=mode,scene=s,arm=r["arm"],seed=r["seed"],method=r["method"],
                                map_id=r["map_id"],**stats))
            print(mode,s,r["arm"],round(stats["ok10_pct"],5),round(stats["lpips"],6),flush=True)
    publish(d,"scores",records)


def collect():
    with patch.multiple(old,ROOT=ROOT,OUT=OUT,PHYSICS=PHYSICS,LEARNING=LEARNING,
                        ARMS=ARMS,TRACKS=TRACKS,freeze=seal):
        old.collect()


if __name__=="__main__":
    assert __debug__
    torch.set_num_threads(1)
    cv2.setNumThreads(1)
    cmd,*args=sys.argv[1:]
    if cmd in ("seal","collect"):
        {"seal":seal,"collect":collect}[cmd]()
    else:
        assert args[0] in TRACKS and args[1] in old.DEV
        torch.cuda.set_per_process_memory_fraction(.19 if cmd=="build" else .073)
        {"build":build,"score":score}[cmd](*args)
