"""Fixed-input field comparison, with deterministic hard decisions and bound controls."""
from pathlib import Path
from unittest.mock import patch
import os
import sys
import cv2
import torch

from experiments import v3bl_eval as legacy
from experiments.v3bl_eval import old, ray_table, packet, form, bound, analytic
from experiments.v3by_fit import ROOT as HOME, OUT, SEEDS, KINDS, restore, read, digest, publish
from experiments.v3br_eval import SOURCES as prior
from experiments.v3bs_maps import ROOT as SUBPIXEL
from splatgain.v3by_revision import SWITCH


ROOT=HOME/"delivery"
TRACKS={**{k:prior[k] for k in ("raw","fixed","bearing","direct")},"symmetric":SUBPIXEL/"symmetric"}
PHYSICS=("base","sequential","finite","untrained")
FIXED=("fixed_pose","anchor_pose","zero_pose","no_return")
EARLIER=("local","plain","external","contact_pool","optical","prior_outside")
LEARNING=(*KINDS,*SWITCH,*FIXED,*EARLIER)
ARMS=PHYSICS+tuple(f"{a}_{k}" for k in SEEDS for a in LEARNING)
assert len(ARMS)==67 and len(set(ARMS))==len(ARMS)


def params():
    weights=legacy.params()
    for q in read(OUT/"models.csv"):
        weights["v3by",q["kind"],int(q["seed"])]=q["final"]
    return weights


def original(name):
    if name=="prior_outside":
        return "v3ah","joint"
    if name in EARLIER:
        return "v3bl",{"local":"joint","contact_pool":"pool"}.get(name,name)
    return "v3by",name if name in KINDS else "joint"


@torch.no_grad()
def build(mode,s):
    d=ROOT/mode/s
    raw,meta=legacy.source(TRACKS[mode]/"external"/s)
    data=old.sensors(raw)
    src=old.construct(data)
    item=old.example(data,source=src)
    b=old.Board(**item["board"])
    depth=data.depth.cpu().numpy().reshape(-1,120,160)
    rays=packet(ray_table(item,depth,workers=2),"cuda")
    c=form(data,src,b)
    f=item["features"]
    meta.update(scene=s,mode=mode,operator=digest(Path(__file__)),field=old.tensor_id(src.field),
          candidates=old.tensor_id(src.owner),features=old.tensor_id(f),support=old.tensor_id(c.direction),
          error=old.tensor_id(c.error),precision=old.tensor_id(c.precision),
          optical=old.tensor_id(rays.survival),incidence=old.tensor_id(rays.ray),indices=old.tensor_id(rays.tile))
    recorded=params()
    rows=[]

    def save(label,k,x,u,identity,ref=None,diagnostic=None):
        a=label if not k else f"{label}_{k}"
        outcome=old.finish(src,x,u,raw,d/a)
        stats={key:"" for key in ("contrast","camera_pressure","ray_pressure")}
        if diagnostic is not None:
            stats={key:float(diagnostic[key].square().mean().sqrt()) for key in stats}
        rows.append(dict(**meta,**outcome,method=label,seed=k,arm=a,model=identity,**stats,
                     norm=float((x-c.anchor).norm()),changed="" if ref is None else int((u!=ref).any(1).sum())))
        print(mode,s,a,outcome["born"],rows[-1]["changed"],round(outcome["shift_mm"],5),flush=True)

    for label in PHYSICS:
        if label=="untrained":
            x,u=analytic(b,c,rays)
        else:
            x,u=old.decide(src,b,f,label,None)
        save(label,0,x,u,"")
    for k in SEEDS:
        torch.use_deterministic_algorithms(True)
        master,weight=restore("joint",k)
        for label in LEARNING:
            family,kind=original(label)
            aux=None
            if label in FIXED:
                x,u=bound(label,c,selected,assignment)
                name=weight
            elif family=="v3by":
                net,name=(master,weight) if kind=="joint" else restore(kind,k)
                how=label if label in SWITCH else "none"
                with torch.autocast("cuda",torch.bfloat16):
                    x,u,aux=net(b,f,rays,c,temperature=.4,hard=True,switch=how)
                    if label=="joint":
                        selected,assignment=x.clone(),u.clone()
                        second,again,_=net(b,f,rays,c,temperature=.4,hard=True,switch=how)
                        assert torch.equal(second,selected) and torch.equal(again,assignment)
                    if label=="silent":
                        assert not aux["contrast"].count_nonzero()
                del net
            elif family=="v3ah":
                net,name=old.restore(kind,k)
                x,u=old.decide(src,b,f,"outside",net)
                del net
            else:
                net,name=legacy.restore(kind,k)
                x,u=legacy.choose(kind,k,net,src,b,f,rays,c)
                del net
            assert name==recorded[family,kind,k]
            save(label,k,x,u,name,assignment,aux)
        del master
        torch.use_deterministic_algorithms(False)
    assert tuple(q["arm"] for q in rows)==ARMS
    publish(d,"sealed",rows)


def seal():
    weights=params()
    rows=[]
    for m in TRACKS:
        count=0
        for s in old.DEV:
            d=ROOT/m/s
            group=read(d/"sealed.csv")
            assert tuple(q["arm"] for q in group)==ARMS
            _,meta=legacy.source(TRACKS[m]/"external"/s)
            for key in ("sensor","track","camera","field","candidates","features","points","bytes","writes",
                        "support","error","precision","optical","incidence","indices","surface_solver"):
                assert len({r[key] for r in group})==1
            for r in group:
                assert all(r[k]==str(v) for k,v in meta.items())
                assert r["operator"]==digest(Path(__file__))
                assert r["applied"]==r["optical_cameras"]
                assert r["map_id"]==digest(d/r["arm"]/"field.sg16")
                assert r["submitted"]==digest(d/r["arm"]/"updated.npy")
                if r["seed"]!="0":
                    family,kind=original(r["method"])
                    assert r["model"]==weights[family,kind,int(r["seed"])]
            for k in SEEDS:
                by={r["method"]:r for r in group if r["seed"]==str(k)}
                assert len({by[a]["assignment"] for a in ("joint",*FIXED[:3])})==1
                assert by["no_return"]["applied"]==by["joint"]["applied"]
                assert float(by["silent"]["contrast"])==0.
            count+=int(group[0]["writes"])
            rows.extend(group)
        assert count==(399 if m=="fixed" else 418)
    assert len(rows)==1340
    publish(OUT,"maps",rows)
    print("sealed",len(rows),flush=True)


def score(m,s):
    with patch.multiple(legacy,ROOT=ROOT,OUT=OUT):
        legacy.score(m,s)


def collect():
    with patch.multiple(old,ROOT=ROOT,OUT=OUT,PHYSICS=PHYSICS,LEARNING=LEARNING,
                        ARMS=ARMS,TRACKS=TRACKS,freeze=seal):
        old.collect()


if __name__=="__main__":
    assert __debug__ and os.environ.get("CUBLAS_WORKSPACE_CONFIG")==":4096:8"
    cv2.setNumThreads(1)
    torch.set_num_threads(1)
    cmd,*args=sys.argv[1:]
    if cmd in ("seal","collect"):
        {"seal":seal,"collect":collect}[cmd]()
    else:
        assert args[0] in TRACKS and args[1] in old.DEV
        torch.cuda.set_per_process_memory_fraction(.195 if cmd=="build" else .078)
        {"build":build,"score":score}[cmd](*args)
