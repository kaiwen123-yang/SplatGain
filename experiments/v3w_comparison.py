"""Pair optimizers, including actual submitted controls and a predeclared policy rule."""
from statistics import mean
from pathlib import Path
import os
import sys
import itertools
import numpy as np

from experiments.v3w_data import MAIN, PUB, DOMAIN, SCENES, EXTRA, read, publish, digest, directory
from experiments.v3w_deploy import KINDS, SEEDS, ALL, INTERVENTIONS
from experiments.v3w_quality import gather, SUMMARY
from experiments.v3v_evaluate import paired


def paired_sources(x, y):
    for k in ("track","views","valid","missing","planned"):
        if x[k]!=y[k]:
            raise ValueError((k,x[k],y[k]))


def baseline(domain,s,a):
    if domain=="original" and a=="go":
        d = Path(os.environ["VR"])/f"run/scores/{s}/go_0"
    else:
        d = DOMAIN[domain]/f"scores/{s}/{a}_0"
    x, = read(d/"summary.csv")
    return x


def compare(domain):
    names = (*ALL,*INTERVENTIONS) if domain=="smooth" else ALL
    scenes = EXTRA if domain=="transfer" else SCENES
    key = "solver_"+domain
    gather(domain,names,scenes,key)
    public = read(PUB/(key+"_quality.csv"))
    rows = []
    for s in scenes:
        examples = {q["arm"]:q for q in public if q["scene"]==s}
        ref = examples["direct"]
        measurements = [read(directory(domain,s,a)/"sealed.csv")[0] for a in names]
        for k in ("sensor","track","writes","points","address","density"):
            if len({r[k] for r in measurements})!=1:
                raise ValueError((k,s))
        for name in ("anchor","go"):
            if domain=="transfer" and not (DOMAIN[domain]/f"scores/{s}/{name}_0/summary.csv").exists():
                continue
            examples[name] = baseline(domain,s,name)
        for a,r in examples.items():
            paired_sources(ref,r)
            if a in ("anchor","go","direct"):
                kind, seeds = a,SEEDS
            else:
                kind,seed = a.rsplit("_",1)
                seeds = (int(seed),)
            for k in seeds:
                rows.append(dict(scene=s, arm=kind, seed=k, **{f:float(r[f]) for f in SUMMARY}))
    out = []
    group = {"transfer":list(EXTRA)} if domain=="transfer" else {
              "dev":[s for s in SCENES if s.startswith("1_")],
              "training":[s for s in SCENES if not s.startswith("1_")]}
    for split,subset in group.items():
        for kind in dict.fromkeys(r["arm"] for r in rows):
            records = [r for r in rows if r["scene"] in subset and r["arm"]==kind]
            assert {r["scene"] for r in records}==set(subset)
            by_scene = {}
            for s in subset:
                seen = [u for u in records if u["scene"]==s]
                by_scene[s] = {k:mean(t[k] for t in seen) for k in SUMMARY}
            out.append(dict(domain=domain,split=split,kind=kind,scenes=len(subset),
                            seeds=len(SEEDS) if kind in KINDS else 1,
                            **{k:mean(q[k] for q in by_scene.values()) for k in SUMMARY}))
    publish(PUB,key+"_summary",out)
    if domain=="transfer":
        return
    dev = [r for r in rows if r["scene"] in group["dev"]]
    pairs = [paired(dev,"attention",ref) for ref in ("direct","pool","external","anchor","go")]
    publish(PUB,key+"_pairs",pairs)
    averages = {r["kind"]:r for r in out if r["split"]=="dev"}
    att, ref = averages["attention"], averages["anchor"]
    verdict = {"domain":domain}
    for k in ("direct","pool","external"):
        verdict["stable_"+k] = next(r["stable"] for r in pairs if r["ref"]==k)
    for k,sign in (("ok10_pct",1),("edge10_pct",1),("mae_cm",-1),("lpips",-1)):
        verdict["keep_"+k]=int((att[k]-ref[k])*sign>=0.)
    verdict["passed"]=int(all(value for k,value in verdict.items() if k!="domain"))
    publish(PUB,key+"_verdict",[verdict])
    print("decision",verdict)


if __name__=="__main__":
    compare(sys.argv[1])
