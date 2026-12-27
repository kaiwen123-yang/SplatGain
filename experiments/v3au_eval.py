"""Complete the v3au development controls on exactly one sealed problem per scene."""
from statistics import mean
import sys
import time
import cv2
import torch
from experiments.v3au_dev import restore as source, panel as sources, ROOT, OUT, DEV, read, publish, digest
from experiments.v3au_fit import restore, SEEDS, version, KINDS
from experiments.v3ah_fit import restore as old_net
from experiments.v3ah_eval import assignments, KEYS, tensor_id
from experiments.v3ae_scene import analytical, close
from experiments.v3ag_maps import score
from splatgain.v3ah_choices import choose
from splatgain.v3au_revision import MODES, analytic
from splatgain.v3au_rays import packet

FIELDS = ROOT/"maps"
BASELINES = ("base","sequential","continuous","finite_seq","finite",
             "priced","priced_frozen","priced_alone","zero_price")
PREVIOUS = ("prev_joint","prev_plain","prev_pool","prev_blank")
VARIANTS = (*KINDS,*MODES,"merged",*PREVIOUS)
ARMS = BASELINES+tuple(f"{arm}_{s}" for s in SEEDS for arm in VARIANTS)


def variant(kind,seed):
    if not seed:
        return kind if kind in BASELINES else None
    if kind in PREVIOUS:
        return "joint" if kind=="prev_blank" else kind.split("_",1)[1]
    return kind if kind in KINDS else "joint"


def params():
    weights={}
    for category,location in (("prev",OUT.parent/"v3ah"),("new",OUT)):
        for r in read(location/"models.csv"):
            weights[category,r["kind"],int(r["seed"])]=r["final"]
    return weights


def obtain(name,seed,cached,weights):
    if not seed:
        return None,""
    actual=variant(name,seed)
    group="prev" if name in PREVIOUS else "new"
    key=(group,actual,seed)
    if key not in cached:
        loader=old_net if group=="prev" else restore
        net,stamp=loader(actual,seed)
        assert stamp==weights[key]
        if actual=="joint" and group=="new":
            cached[key]=(net,stamp)
        return net,stamp
    return cached[key]


def decide(name,src,b,features,table,net):
    if name in ("base","sequential","continuous"):
        x,a,_=analytical(src,"joint" if name=="continuous" else name)
        return x,a.reshape(-1,2)
    if name in ("finite","finite_seq"):
        return choose(b,mode="joint" if name=="finite" else "sequential")
    if name in BASELINES:
        mode={"priced_frozen":"frozen","priced_alone":"alone"}.get(name,"joint")
        return analytic(b,table,mode=mode,use_price=name!="zero_price")
    if name in PREVIOUS:
        return assignments(net,b,features,name.split("_",1)[1])[:2]
    how=name if name in MODES else "none"
    with torch.autocast("cuda",torch.bfloat16):
        return net(b,features,table,temperature=.4,hard=True,switch=how)[:2]


@torch.no_grad()
def build(s,preflight=False):
    assert s in DEV
    torch.set_num_threads(1)
    torch.cuda.set_per_process_memory_fraction(.13)
    cv2.setNumThreads(1)
    model_id=version()
    src,b,z,raw,meta,receipt=source(s)
    table=packet(raw,"cuda")
    merged=packet(raw,"cuda",pooled=True)
    weights={} if preflight else params()
    folder=(ROOT/"preflight" if preflight else FIELDS)/s
    folder.mkdir(exist_ok=True,parents=True)
    entries,measures=[],[]
    frozen=tensor_id(src.field)
    assert frozen==receipt["field"]
    for seed in (0,*SEEDS):
        cache={}
        if preflight and seed:
            break
        for key in BASELINES if not seed else VARIANTS:
            name=key if not seed else f"{key}_{seed}"
            net,sig=obtain(key,seed,cache,weights)
            torch.cuda.synchronize()
            start=time.monotonic()
            x,u=decide(key,src,b,z,merged if key=="merged" else table,net)
            torch.cuda.synchronize()
            seconds=time.monotonic()-start
            assert torch.count_nonzero(x[:6])==0 and torch.isfinite(x).all() and torch.isfinite(u).all()
            if key=="joint":
                ref=x.clone(),u.clone()
            if seed:
                fixed,prior=ref
                delta=(prior!=u)&b.available
                measures.append(dict(scene=s,arm=name,method=key,seed=seed,
                            tiles=int(b.available.any(1).sum()),changed=int(delta.any(1).sum()),
                            changed_old=int(delta[:,0].sum()),changed_birth=int(delta[:,1].sum()),
                            pose_l1=float((fixed-x).abs().sum())))
            sealed=close(src,x,u.flatten(),folder/name,meta,name,steps=1)
            assert sealed["base_sha"]==frozen and sealed["slots_sha"]==receipt["owner"]
            entries.append(dict(**sealed,method=key,seed=seed,checkpoint=sig,features=receipt["features"],
                                training=model_id,board=receipt["source"],action=tensor_id(u),decision_s=seconds,
                                peak_bytes=torch.cuda.max_memory_allocated()))
            del net
    assert tuple(r["arm"] for r in entries)==(BASELINES if preflight else ARMS)
    assert len({r["points"] for r in entries})==len({r["bytes"] for r in entries})==1
    assert tensor_id(src.field)==frozen and tensor_id(z)==receipt["features"]
    if not preflight:
        publish(folder,"decisions",measures)
    publish(folder,"sealed",entries)
    print("sealed",s,len(entries),len(measures),flush=True)


def panel():
    sources()
    weights=params()
    rows,records=[],[]
    model_id=version()
    for s in DEV:
        folder=FIELDS/s
        group=read(folder/"sealed.csv")
        assert tuple(r["arm"] for r in group)==ARMS
        anchor,=[q for q in read(OUT/"development.csv") if q["scene"]==s]
        for r in group:
            file=folder/r["arm"]
            assert digest(file/"applied.npy")==r["poses"] and digest(file/"field.sg16")==r["map_id"]
            assert r["training"]==model_id and r["board"]==anchor["source"]
            assert r["sensor"]==anchor["sensor"] and r["features"]==anchor["features"]
            assert r["base_sha"]==anchor["field"] and r["slots_sha"]==anchor["owner"]
            if r["checkpoint"]:
                seed=int(r["seed"])
                group_key="prev" if r["method"] in PREVIOUS else "new"
                assert weights[group_key,variant(r["method"],seed),seed]==r["checkpoint"]
        assert all(len({r[k] for r in group})==1 for k in ("points","bytes","track","writes"))
        rows.extend(group)
        records.extend(read(folder/"decisions.csv"))
    assert len(rows)==264 and len(records)==228
    assert sum(int(r["writes"]) for r in rows)==399*len(ARMS)
    publish(OUT,"maps",rows)
    publish(OUT,"decisions",records)


def collect():
    panel()
    all_scores=[]
    for s in DEV:
        d=FIELDS/s
        group=read(d/"scores.csv")
        assert tuple(r["arm"] for r in group)==ARMS
        for r,h in zip(group,read(d/"sealed.csv"),strict=True):
            assert r["key"]==h["map_id"] and digest(d/r["arm"]/"views.csv")==r["table"]
            assert int(r["gained"])-int(r["harmed"])==int(r["net"])
            all_scores.append(dict(**r,method=h["method"],seed=int(h["seed"]),
                              admission=int(h["nonzero_new"]),active=int(h["active_old"]),shift_mm=float(h["translation_mm"])))
    index={(q["scene"],q["method"],q["seed"]):q for q in all_scores}
    assert len(index)==264
    summary,paired=[],[]
    for k in BASELINES+VARIANTS:
        rows=[q for q in all_scores if q["method"]==k]
        assert sum(int(q["views"]) for q in rows)==(81 if k in BASELINES else 243)
        summary.append(dict(arm=k,fields=len(rows),**{metric:mean(float(q[metric]) for q in rows)
                             for metric in (*KEYS,"admission","active","shift_mm")}))
        if k=="joint":
            continue
        diffs={}
        for s in DEV:
            for seed in SEEDS:
                a=index[s,"joint",seed]
                b=index[s,k,0 if k in BASELINES else seed]
                diffs[s,seed]={key:float(a[key])-float(b[key]) for key in KEYS}
        delta={key:mean(q[key] for q in diffs.values()) for key in KEYS}
        by_scene={s:mean(diffs[s,p]["ok10_pct"] for p in SEEDS) for s in DEV}
        by_seed={"seed"+str(p):mean(diffs[s,p]["ok10_pct"] for s in DEV) for p in SEEDS}
        delete=[mean(v for j,v in by_scene.items() if j!=s) for s in DEV]
        passed=(delta["ok10_pct"]>0. and delta["edge10_pct"]>=0. and delta["miss_pct"]<=0.
                and sum(v>0. for v in by_scene.values())>=3 and min(by_seed.values())>0.)
        paired.append(dict(control=k,**delta,wins=sum(v["ok10_pct"]>0. for v in diffs.values()),
                      min_leave=min(delete),max_leave=max(delete),**by_scene,**by_seed,passed=int(passed)))
    factorial=[]
    for s in DEV:
        for seed in SEEDS:
            effect={key:sum(sign*float(index[s,k,seed][key]) for k,sign in
                        (("joint",1),("plain",1),("pose",-1),("ray",-1))) for key in KEYS}
            factorial.append(dict(scene=s,seed=seed,**effect))
    publish(OUT,"scores",all_scores)
    publish(OUT,"summary",summary)
    publish(OUT,"paired",paired)
    publish(OUT,"interaction",factorial)
    print("verified",len(all_scores),"maps",sum(int(r["views"]) for r in all_scores),"readings",flush=True)


if __name__=="__main__":
    assert __debug__
    torch.set_num_threads(1)
    cv2.setNumThreads(1)
    command=sys.argv[1]
    if command in ("panel","collect"):
        {"panel":panel,"collect":collect}[command]()
    elif command in ("build","preflight"):
        build(sys.argv[2],preflight=command=="preflight")
    else:
        assert command=="score" and sys.argv[2] in DEV
        score(sys.argv[2],FIELDS)
