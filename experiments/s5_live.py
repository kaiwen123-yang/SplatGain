"""Sensor-only conditional editing. Select first, build selected tokens, then re-render."""
import argparse
from dataclasses import asdict
from pathlib import Path
import sys
import json
from time import perf_counter
import cv2
import torch
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT),str(ROOT/"src")]
from experiments.s5_select import S5,FOLDS,SEEDS,restore,save_json,Direct
from experiments.s5_fit import Expert
from experiments.s4_deadline import RGBDStream,frames,digest,Tiled
from experiments.s4_live import evaluate
from splatgain.refinement import Policy,Refinement
from splatgain.correction import Correction
from splatgain.opportunity import Opportunity
from splatgain.stream import render_current


def policies(part):
    group = {
        "base":Policy("base"),
        "attention":Policy("attention"),
        "matched":Policy("mlp"),
        "random":Policy("attention",route="random"),
        "full":Policy("attention",route="all"),
        "rich":Policy("attention_longrank",route="conflict"),
    }
    if part=="timing":
        return group,(11,)
    if part=="replicas":
        return group,(29,47)
    if part=="lifetime":
        return {"expire_base":Policy("base",lifetime="age1"),
                "expire_long":Policy("attention_long",lifetime="age1"),
                "expire_mlp":Policy("mlp_long",lifetime="age1"),
                "expire_rich":Policy("attention_longrank",route="conflict",lifetime="age1")},SEEDS
    if part=="routing":
        return {"wrong":Policy("attention",intervention="wrong"),
                "off":Policy("attention",intervention="off"),
                "conflict":Policy("attention",route="conflict"),
                "high":Policy("attention",route="high")},SEEDS
    if part=="long":
        return {"long":Policy("attention_long"),"long_mlp":Policy("mlp_long"),
                "rich_mlp":Policy("mlp_longrank",route="conflict"),
                "rich_wrong":Policy("attention_longrank",route="conflict",intervention="wrong")},SEEDS
    if part=="correction":
        return {"correct":Policy("attention_mixed"),"correct_mlp":Policy("mlp_mixed"),
                "correct_wrong":Policy("attention_mixed",intervention="wrong"),
                "correct_random":Policy("attention_mixed",route="random")},SEEDS
    if part=="durable":
        return {"tier_base":Policy("base",tiered=True,lifetime="age1"),
                "tier_long":Policy("attention_long",tiered=True,lifetime="age1"),
                "tier_mlp":Policy("mlp_long",tiered=True,lifetime="age1"),
                "tier_correct":Policy("attention_mixed",tiered=True,lifetime="age1")},SEEDS
    if part=="bound":
        return {"bounded_base":Policy("base",bounded=True),
                "bounded_long":Policy("attention_long",bounded=True),
                "bounded_mlp":Policy("mlp_long",bounded=True),
                "bounded_expire":Policy("attention_long",bounded=True,lifetime="age1")},SEEDS
    if part=="learned":
        return {"learn_correct":Policy("attention_mixed",route="regret"),
                "learn_mlp":Policy("mlp_mixed",route="regret"),
                "learn_long":Policy("attention_long",route="regret"),
                "learn_old":Policy("mlp_long",route="regret")},SEEDS
    if part=="safety":
        return {"safe_att":Policy("attention_mixed",route="regret",tiered=True,lifetime="age1"),
                "safe_mlp":Policy("mlp_mixed",route="regret",tiered=True,lifetime="age1"),
                "safe_wrong":Policy("attention_mixed",route="regret",tiered=True,lifetime="age1",intervention="wrong"),
                "safe_full":Policy("attention_mixed",route="all",tiered=True,lifetime="age1")},SEEDS
    raise ValueError("unknown live suite")


def load_models(n,a,group,seeds):
    first = json.loads((S5/"select.json").read_bytes())["clips"][n]
    sources = ("fits","retry","focus") if any(v.mode.endswith("_mixed") for v in group.values()) else ("fits","retry")
    locks = {(item["design"],item["seed"]):item for key in sources
             for item in json.loads((S5/(key+".json")).read_bytes())["fits"] if item["held"]==n}
    nets = {}
    for s in seeds:
        h = first[str(s)]["weights"]
        if n in first[str(s)]["train"]:
            raise ValueError("local split")
        nets["base",s] = restore(Direct("local"),a.local/f"{n}_base_{s}.npz",h),h
        if any(v.route in ("regret","harm","utility") for v in group.values()):
            r = next(v for v in json.loads((S5/"gate.json").read_bytes())["fits"]
                     if (v["kind"],v["held"],v["seed"])==("primary",n,s))
            if n in r["train"]:
                raise ValueError("router split")
            nets["router",s] = restore(Opportunity(),a.gate/f"{n}_primary_{s}.npz",r["weights"]),r["weights"]
        for cfg in group.values():
            mode = cfg.mode
            if (mode,s) in nets:
                continue
            lock = locks[mode,s]
            if n in lock["train"]:
                raise ValueError("expert split")
            path = a.retry if "long" in mode else a.primary
            h = lock["weights"]
            if mode.endswith("_mixed"):
                path = a.focus
                net = Correction(mode.split("_")[0])
            else:
                net = Expert(mode.split("_")[0])
            nets[mode,s] = restore(net,path/f"{n}_{mode}_{s}.npz",h),h
    return nets


def produce(items,networks,cfg,seed,backend,all_frames=False):
    cv2.setRNGSeed(2407)
    tracking = RGBDStream(stride=4,max_additions=3072)
    base,h = networks.get(("base",seed),(None,None))
    expert,w = networks.get((cfg.mode,seed),(None,None)) if cfg.mode!="base" else (None,None)
    router = None
    if cfg.route in ("regret","harm","utility"):
        router = networks["router",seed][0]
    engine = Refinement(cfg,seed,base,expert,router)
    details,elapsed,checks,states,snapshot = [],[],[],[],[]
    for f in items:
        t = perf_counter()
        row = tracking.push(f)
        if not row["committed"]:
            raise ValueError(("lost",f.uid))
        pose = np.asarray(row["pose"])
        edit = engine.update(tracking.mapper,f,pose)
        image = render_current(tracking,f,backend)[0]
        elapsed.append((perf_counter()-t)*1000)
        if not np.isfinite(image).all():
            raise ValueError("nonfinite rendering")
        field = {k:v.numpy() for k,v in vars(tracking.mapper.field).items()}
        checks.append(digest(pose,field["ids"],field["center"],field["rgb"]))
        if all_frames or edit is not None:
            snapshot.append(field)
        if edit is not None:
            details.append(edit)
            states.append(tracking.mapper.fingerprint)
    result = dict(base=h,expert=w,policy=asdict(cfg),seed=seed,states=states,
                  centres=digest(np.array(checks,dtype="S64")),actions=[e["actions"] for e in details],
                  cohorts=[e["cohort"] for e in details],local=[e.get("local") for e in details],
                  selected=[e["selected"] for e in details],retired=[e["retired"] for e in details])
    timing = dict(elapsed=elapsed,**{k:[v[k] for v in details]
                  for k in ("local_ms","expert_ms","surface_ms","decision_ms")})
    return result,snapshot,timing


def run(n,a):
    group,seeds = policies(a.part)
    models = load_models(n,a,group,seeds)
    seq,items,origin,factor = frames(n,a.work)
    prev = json.loads((ROOT/f"results/s4/direct/{n}.json").read_bytes())["arms"]
    backend = Tiled("cuda")
    jobs = dict(keep=(Policy("keep"),None))
    jobs.update({f"{key}_{s}":(cfg,s) for s in seeds for key,cfg in group.items()})
    orders = [list(jobs)]
    if a.part=="timing":
        for k in ("base_11","attention_11","matched_11"):
            produce(items[:3],models,*jobs[k],backend)
        orders.append(orders[0][::-1])
    logs,maps,timing = {},{},{}
    ctrl = json.loads((ROOT/f"results/s3/live/{n}.json").read_bytes())["arms"]["keep"]
    if ctrl["centres"]!=prev["keep"]["centres"]:
        raise ValueError("S3 and S4 controls differ")
    for j,order in enumerate(orders):
        for k in order:
            cfg,s = jobs[k]
            log,fields,t = produce(items,models,cfg,s,backend)
            if log["centres"]!=ctrl["centres"] or log["cohorts"]!=[e["edit"]["cohort"]
                            for e in ctrl["events"] if "edit" in e]:
                raise ValueError("different trajectory or candidate IDs")
            if s is not None and log["local"]!=prev[f"local_{s}"]["actions"]:
                raise ValueError(("frozen local proposal changed",n,k))
            if not j:
                logs[k],maps[k] = log,fields
            elif logs[k]!=log:
                raise ValueError("second order changed decisions")
            if a.part=="timing":
                timing.setdefault(k,[]).append(t)
            print(n,j,k,round(float(np.mean(t["elapsed"])),1),flush=True)
    evaluate(seq,dict(factor=factor),items,maps,logs,{},backend)
    for k,v in logs.items():
        if k=="keep" or k.startswith("base_"):
            target = prev[k.replace("base_","local_")]
            for clock in ("arrival","final"):
                if target[clock]["per_view"]!=v[clock]["per_view"]:
                    raise ValueError("control drift")
    return dict(manifest=seq.sha,orders=orders,arms=logs,timing=timing)


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--work",type=Path,default=ROOT/"work")
    p.add_argument("--part",choices=("timing","replicas","lifetime","routing","long","correction","durable","bound","learned","safety"),required=True)
    p.add_argument("--gate",type=Path)
    p.add_argument("--focus",type=Path)
    for k in ("local","primary","retry","folder"):
        p.add_argument("--"+k,type=Path,required=True)
    p.add_argument("--names",nargs="+",choices=(*FOLDS,"meeting"),default=(*FOLDS,"meeting"))
    a = p.parse_args()
    a.folder.mkdir(exist_ok=True,parents=True)
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    cv2.setNumThreads(1)
    for n in a.names:
        dst = a.folder/(n+".json")
        if dst.exists():
            raise FileExistsError(dst)
        save_json(dst,run(n,a))
