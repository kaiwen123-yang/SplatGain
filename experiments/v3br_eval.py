"""Only the incremental displacement due to an action, with common geometry removed."""
from pathlib import Path
from hashlib import sha256
from statistics import mean
from unittest.mock import patch
import os
import sys
import cv2
import torch
from experiments import v3bl_eval as basis
from experiments.v3bl_eval import old,read,digest,publish,SEEDS,restore,ray_table,packet,form
from experiments.v3bk_fit import ROOT as LANDMARK
from experiments.v3bn_maps import ROOT as FAST
from splatgain.v3br_relative import alternatives

ROOT=old.RUN/"relative"
OUT=old.RUN/"results/v3br"
SOURCES=dict(**basis.TRACKS,bearing=LANDMARK/"bearing",direct=FAST/"direct")
CONDITIONS=("origin","common","joint","relative","centered","reverse","half","double")
TRAINED=("plain","pool","external","profile","mute")
REST=("optical","prior_outside","ray_outside")
LABELS=(*CONDITIONS,*TRAINED,*REST)
ARMS=("base",*(f"{a}_{j}" for j in SEEDS for a in LABELS))
assert len(ARMS)==49


def label(a):
    return basis.architecture(a),a if a in (*TRAINED[:-1],"optical") else "joint"


@torch.no_grad()
def build(mode,s):
    d=ROOT/mode/s
    raw,meta=basis.source(SOURCES[mode]/"external"/s)
    data=old.sensors(raw)
    src=old.construct(data)
    item=old.example(data,source=src)
    b=old.Board(**item["board"])
    depth=data.depth.cpu().numpy().reshape(-1,120,160)
    rays=packet(ray_table(item,depth,workers=2),"cuda")
    st=form(data,src,b)
    f=item["features"]
    meta.update(scene=s,mode=mode,operator=digest(Path(__file__)),field=old.tensor_id(src.field),
              candidates=old.tensor_id(src.owner),features=old.tensor_id(f),support=old.tensor_id(st.direction),
              error=old.tensor_id(st.error),precision=old.tensor_id(st.precision),ray=old.tensor_id(rays.survival))
    registered=basis.params()
    rows=[]
    def save(name,j,x,u,weight,reference=None):
        destination=name if not j else f"{name}_{j}"
        seal=old.finish(src,x,u,raw,d/destination)
        t=dict(**meta,**seal,method=name,seed=j,arm=destination,model=weight,
               relative_norm=float((x-st.anchor).norm()),tangent=old.tensor_id(x),
               shifted_actions="" if reference is None else int((u!=reference).any(1).sum()))
        rows.append(t)
        print(mode,s,destination,seal["born"],round(seal["shift_mm"],4),flush=True)
    x,u=old.decide(src,b,f,"base",None)
    save("base",0,x,u,"")
    for j in SEEDS:
        torch.use_deterministic_algorithms(True)
        net,identity=restore("joint",j)
        assert identity==registered["v3bl","joint",j]
        pose,actions=basis.choose("joint",j,net,src,b,f,rays,st)
        second,again=basis.choose("joint",j,net,src,b,f,rays,st)
        assert torch.equal(actions,again) and torch.equal(pose,second)
        choices=alternatives(st,actions)
        assert torch.equal(pose,choices["joint"])
        d.mkdir(exist_ok=True,parents=True)
        # Retain the exact discrete assignments used before optical fitting.
        dump=d/(str(j)+"_actions.pt")
        torch.save(actions.detach().cpu(),dump)
        assert torch.equal(torch.load(dump,map_location="cpu",weights_only=True),actions.cpu())
        for name in CONDITIONS:
            save(name,j,choices[name],actions,identity,actions)
        for kind in (*TRAINED,*REST):
            if kind=="mute":
                model,w=net,identity
            elif kind=="prior_outside":
                model,w=old.restore("joint",j)
            elif kind=="ray_outside":
                model,w=basis.earlier("joint",j)
            else:
                model,w=restore(kind,j)
            family,network=label(kind)
            assert w==registered[family,network,j]
            xx,uu=basis.choose(kind,j,model,src,b,f,rays,st)
            if kind in TRAINED:
                xx=alternatives(st,uu)["relative"]
            save(kind,j,xx,uu,w,actions)
            del model
        del net
        torch.use_deterministic_algorithms(False)
    publish(d,"sealed",rows)


def seal():
    models=basis.params()
    ledger=[]
    for m in SOURCES:
        for s in old.DEV:
            d=ROOT/m/s
            rows=read(d/"sealed.csv")
            assert tuple(r["arm"] for r in rows)==ARMS
            _,meta=basis.source(SOURCES[m]/"external"/s)
            for k in ("sensor","camera","track","field","candidates","features","support","error","precision",
                      "points","bytes","ray"):
                assert len({q[k] for q in rows})==1
            for r in rows:
                assert all(r[k]==str(v) for k,v in meta.items())
                assert digest(d/r["arm"]/"field.sg16")==r["map_id"]
                assert digest(d/r["arm"]/"updated.npy")==r["submitted"]
                assert r["applied"]==r["optical_cameras"] and r["operator"]==digest(Path(__file__))
                if r["seed"]!="0":
                    a,b=label(r["method"])
                    assert r["model"]==models[a,b,int(r["seed"])]
            for j in SEEDS:
                items=[r for r in rows if r["method"] in CONDITIONS and int(r["seed"])==j]
                assert len(items)==8 and all(int(r["shifted_actions"])==0 for r in items)
                motion=torch.load(d/(str(j)+"_actions.pt"),map_location="cpu",weights_only=True)
                assert {r["assignment"] for r in items}=={old.tensor_id(motion)}
            ledger+=rows
    assert len(ledger)==980
    OUT.mkdir(exist_ok=True,parents=True)
    publish(OUT,"maps",ledger)
    print("sealed",len(ledger),flush=True)


def score(m,s):
    with patch.multiple(basis,OUT=OUT,ROOT=ROOT):
        basis.score(m,s)


def collect():
    data,summary,pairs=[],[],[]
    for m in SOURCES:
        block={}
        for s in old.DEV:
            d=ROOT/m/s
            rows=read(d/"scores.csv")
            assert [r["arm"] for r in rows]==list(ARMS)
            for r in rows:
                assert r["table"]==digest(d/r["arm"]/"views.csv")
                assert r["map_id"]==digest(d/r["arm"]/"field.sg16")
                block[s,r["method"],r["seed"]]=r
            data+=rows
        for a in ("base",*LABELS):
            q=[v for (s,k,j),v in block.items() if k==a]
            assert sum(int(v["views"]) for v in q)==81*(1 if a=="base" else 3)
            summary.append(dict(mode=m,arm=a,fields=len(q),**{k:mean(float(r[k]) for r in q) for k in old.METRICS}))
            if a=="relative":
                continue
            diffs={}
            for s in old.DEV:
                for j in SEEDS:
                    x=block[s,"relative",str(j)]
                    y=block[s,a,str(0 if a=="base" else j)]
                    diffs[s,j]={k:float(x[k])-float(y[k]) for k in old.METRICS}
            by_scene={s:mean(q["ok10_pct"] for (c,j),q in diffs.items() if c==s) for s in old.DEV}
            by_seed={"seed"+str(j):mean(q["ok10_pct"] for (s,l),q in diffs.items() if j==l) for j in SEEDS}
            means={k:mean(q[k] for q in diffs.values()) for k in old.METRICS}
            pass_all=(min(by_seed.values())>0. and sum(t>0. for t in by_scene.values())>=3 and
                      means["ok10_pct"]>0 and means["edge10_pct"]>=0 and means["miss_pct"]<=0)
            pairs.append(dict(mode=m,control=a,**means,**by_scene,**by_seed,passed=int(pass_all)))
    assert len(data)==980 and sum(int(q["views"]) for q in data)==19845
    publish(OUT,"scores",data)
    publish(OUT,"summary",summary)
    publish(OUT,"paired",pairs)
    print("verified",len(data),"fields",sum(int(q["views"]) for q in data),"observations",flush=True)


if __name__=="__main__":
    assert __debug__ and os.environ.get("CUBLAS_WORKSPACE_CONFIG")==":4096:8"
    cv2.setNumThreads(1)
    torch.set_num_threads(1)
    op,*args=sys.argv[1:]
    if op in ("seal","collect"):
        {"seal":seal,"collect":collect}[op]()
    else:
        assert args[0] in SOURCES and args[1] in old.DEV
        torch.cuda.set_per_process_memory_fraction(.195 if op=="build" else .075)
        {"build":build,"score":score}[op](*args)
