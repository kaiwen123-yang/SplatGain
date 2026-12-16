"""Independent, sensor-only rollouts. Isolated timing runs also keep intermediate frames."""
from argparse import ArgumentParser
from pathlib import Path
from time import perf_counter
import sys
import json
import numpy as np
import torch
import cv2

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT),str(ROOT/"src")]
from experiments.s6_decisions import parameters,S6,S5,load,ALL,SEEDS,ROUTES,EXTRA,save_json
from experiments.s6_sparse import get_model
from experiments.s4_deadline import RGBDStream,digest,frames,Tiled,evaluate as deadline
from experiments.s4_live import evaluate
from splatgain.stream import render_current
from splatgain.multiview import Probe
from splatgain.online import StreamPolicy

SUITES = {
    "primary":{"call":"learned","matched":"learned","own":"learned","local":"learned","local_tier":"tier"},
    "equal":{"fixed":"learned","fixed_mlp":"learned","fixed_wrong":"learned","fixed_current":"learned",
             "fixed_off":"learned"},
    "controls":{"fixed_random":"learned","fixed_conflict":"learned","fixed_regret":"learned",
                "full":"learned","full_mlp":"learned"},
    "duration":{"fixed_one":"one","fixed_permanent":"permanent","fixed_tier":"tier","fixed_inner":"inner",
                "fixed_outer":"outer","fixed_cap2":"cap2"},
    "priced":{"no_price":"learned","no_price_mlp":"learned","discount":"learned",
              "no_price_current":"learned","no_price_wrong":"learned"},
    "safe":{"local_inner":"inner","fixed_mlp_inner":"inner","fixed_wrong_inner":"inner",
            "fixed_current_inner":"inner","no_price_inner":"inner","no_price_mlp_inner":"inner"},
    "conditional":{"hurdle":"inner","hurdle_mlp":"inner","hurdle_wrong":"inner",
                   "hurdle_current":"inner","hurdle_low":"inner","hurdle_charge":"inner"},
    "freedom":{"local":"unbounded","full":"unbounded","full_mlp":"unbounded",
                "full_wrong":"unbounded","full_current":"unbounded"},
    "cap":{"local_cap2":"cap2","fixed_mlp_cap2":"cap2","fixed_current_cap2":"cap2",
           "fixed_wrong_cap2":"cap2","fixed_middle2":"middle2","fixed_middle3":"middle3"},
    "cap_gate":{"hurdle_cap2":"cap2","hurdle_mlp_cap2":"cap2","hurdle_wrong_cap2":"cap2",
                "fixed_random_cap2":"cap2","fixed_regret_cap2":"cap2","fixed_conflict_cap2":"cap2"},
    "follow":{"local_middle2":"middle2","fixed_middle2":"middle2",
              "fixed_mlp_middle2":"middle2","fixed_wrong_middle2":"middle2"},
    "budget":{"local_tier":"tier","call":"learned","matched":"learned","local_cap2":"cap2",
              "fixed_cap2":"cap2","fixed_mlp_cap2":"cap2","hurdle_cap2":"cap2","hurdle_mlp_cap2":"cap2"},
}
CHOICES = {**ROUTES,**EXTRA,**{k:(k,"attention","normal")
           for k in ("hurdle","hurdle_low","hurdle_charge")},
           "hurdle_mlp":("hurdle","mlp","normal"),
           **{k+"_"+v:(k,"attention",v) for k in ("hurdle","full") for v in ("wrong","current")}}


def config(key,life):
    name = key if key in CHOICES else key.removesuffix("_"+life)
    return CHOICES[name]


def simulate(items,networks,probe,spec,backend,save_all=False):
    cv2.setRNGSeed(2407)
    mapper = RGBDStream(stride=4,max_additions=3072)
    engine = None
    if spec:
        key,s,life = spec
        engine = StreamPolicy(networks[s],probe,s,config(key,life),life)
    maps,checks,edits,times,measure = [],[],[],[],[]
    for i,f in enumerate(items):
        start = perf_counter()
        r = mapper.push(f)
        if not r["committed"]:
            raise ValueError(("lost",f.uid))
        pose = np.asarray(r["pose"])
        event = engine.update(mapper.mapper,f,pose) if engine else None
        image = render_current(mapper,f,backend)[0]
        times.append(1000*(perf_counter()-start))
        if not np.isfinite(image).all():
            raise FloatingPointError("invalid render")
        field = {k:v.numpy() for k,v in vars(mapper.mapper.field).items()}
        checks.append(digest(pose,field["ids"],field["center"],field["rgb"]))
        if save_all or i%3==2:
            maps.append(field)
        if i%3==2:
            entry = event or {}
            measure.append(entry.pop("timing",{}))
            edits.append(dict(state=mapper.mapper.fingerprint,**entry))
    log = dict(centres=digest(np.array(checks,dtype="S64")),events=edits)
    return log,maps,dict(elapsed=times,edits=measure)


def run(a,n):
    seq,items,origin,factor = frames(n,a.work)
    original = json.loads((S5/f"durable/{n}.json").read_bytes())["arms"]
    backend,probe = Tiled("cuda"),Probe()
    networks = {s:load(a,n,s) for s in a.seeds}
    series = SUITES[a.part]
    if any(k.startswith("hurdle") for k in series):
        for seed,net in networks.items():
            net["hurdle"] = get_model(a,n,seed)
    jobs = {"keep":None}
    jobs.update({f"{k}_{s}":(k,s,v) for s in a.seeds for k,v in series.items()})
    benchmark = a.timing and a.seeds==[11] and a.part=="budget"
    if benchmark:
        from experiments.s4_live import previous_fit,S3,training,data_for,state,build
        from experiments.s4_deadline import restore as replay
        prior = json.loads((ROOT/f"results/s3/live/{n}.json").read_bytes())["arms"]["switch_mlp_mean_11"]
        names = [k for k in ALL[:-1] if k!=n]
        strong = previous_fit(S3["mlp_mean"],training(data_for(a.proxy,names),names,True),11)[0]
        if state(strong)!=prior["weights"]:
            raise ValueError("S3 weights drift")
        low = Tiled("cuda",blur_var=.09/16)
        build(items[:3],"network",low,backend,strong,shared=True,guard="switch")
        jobs["strong"] = None
    orders = [list(jobs)]
    if a.timing:
        if len(a.seeds)!=1:
            raise ValueError("one seed per timing run")
        simulate(items[:3],networks,probe,("fixed",a.seeds[0],"learned"),backend)
        orders.append(orders[0][::-1])
    logs,maps,timing = {},{},{}
    for j,order in enumerate(orders):
        for label in order:
            spec = jobs[label]
            if label=="strong":
                log,_ = build(items,"network",low,backend,strong,shared=True,guard="switch")
                v = [e for e in log["events"] if "edit" in e]
                ref = [e for e in prior["events"] if "edit" in e]
                if any(b["state"]!=c["state"] or b["edit"]["cohort"]!=c["edit"]["cohort"]
                       for b,c in zip(v,ref,strict=True)):
                    raise ValueError("S3 decisions differ")
                r = dict(centres=log["centres"],states=[e["state"] for e in v],
                         actions=[e["edit"]["actions"] for e in v])
                t = dict(elapsed=[e["ms"] for e in log["events"]],
                         edits=[dict(decision_ms=e["edit"]["decision_ms"]) for e in v])
                fields = None
            else:
                r,fields,t = simulate(items,networks,probe,spec,backend,a.timing)
            if r["centres"]!=original["keep"]["centres"]:
                raise ValueError("trajectory drift")
            if spec:
                reference = original[f"tier_base_{spec[1]}"]
                if ([z["cohort"] for z in r["events"]]!=reference["cohorts"]
                    or [z["local"] for z in r["events"]]!=reference["local"]):
                    raise ValueError("changed membership or initial proposals")
                if spec[0]=="local_tier" and [z["state"] for z in r["events"]]!=reference["states"]:
                    raise ValueError("original tier drift")
            if j==0:
                logs[label] = r
                maps[label] = fields
            elif r!=logs[label]:
                raise ValueError("order changed choices")
            if a.timing:
                timing.setdefault(label,[]).append(t)
            print(n,j,label,round(np.mean(t["elapsed"]),1),flush=True)
    if benchmark:
        maps["strong"] = replay(items,logs["strong"])
    evaluate(seq,dict(factor=factor),items,{k:v[2::3] if a.timing else v for k,v in maps.items()},
             logs,{},backend)
    for stage in ("arrival","final"):
        if benchmark and logs["strong"][stage]["per_view"]!=prior[stage]["per_view"]:
            raise ValueError("different strong control")
        if logs["keep"][stage]["per_view"]!=original["keep"][stage]["per_view"]:
            raise ValueError("reference drift")
    result = dict(manifest=seq.sha,part=a.part,seeds=a.seeds,arms=logs,orders=orders)
    if a.timing:
        queries = seq.scoring()
        result["timing"] = timing
        result["deadlines"] = {k:deadline(t,logs[k],maps[k],queries,origin,factor,backend)
                               for k,t in timing.items()}
    return result


if __name__=="__main__":
    p = ArgumentParser(description=__doc__)
    parameters(p)
    p.add_argument("--work",type=Path,default=ROOT/"work")
    p.add_argument("--names",nargs="+",choices=ALL,default=ALL)
    p.add_argument("--seeds",nargs="+",type=int,choices=SEEDS,default=SEEDS)
    p.add_argument("--folder",type=Path,required=True)
    p.add_argument("--hurdle",type=Path)
    p.add_argument("--proxy",type=Path,default=ROOT/"work/s2/paired01")
    p.add_argument("--part",choices=tuple(SUITES),required=True)
    p.add_argument("--timing",action="store_true")
    a = p.parse_args()
    a.folder.mkdir(exist_ok=True,parents=True)
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    cv2.setNumThreads(1)
    for n in a.names:
        path = a.folder/(n+".json")
        if path.exists():
            raise FileExistsError(path)
        save_json(path,run(a,n))
