"""Independent standard-library audit of pose-conditioned choices and their matched scores.

All deltas here are raw joint minus control. Negative is better for errors.
The legacy v3ah pairs table sign-reverses errors; v3aq paired does not.
"""
import csv
import json
from pathlib import Path
from statistics import mean
import sys

HOME = Path(__file__).resolve().parents[1]/"results"
SCENES = ("1_desk","1_desk2","1_xyz","1_room")
SEEDS = ("11","29","47")
TYPES = ("joint","plain","pool","external")
KEYS = ("ok10_pct","ok2_pct","edge10_pct","miss_pct","mae_cm","close_pct","r3_ok10_pct",
        "r3_side_false_pct","r3_three_shape_pct","r7_three_shape_pct","psnr","ssim","lpips")
FLIP = {"miss_pct","mae_cm","close_pct","r3_side_false_pct","lpips"}


def table(name):
    with name.open(encoding="utf8") as f:
        return list(csv.DictReader(f))


def equal(a,b):
    assert abs(float(a)-float(b))<=1.e-8, (a,b)


def domains(folder,which=None,*,rays=False):
    integrated = which is not None
    def load(name):
        return [r for r in table(folder/(name+".csv")) if r.get("mode")==which]
    fields,scores,means = [load(f) for f in ("maps","scores","summary")]
    pairs = load("paired" if integrated or rays else "pairs")
    training = table(folder.parent/"v3ah/models.csv")
    models = {(r["kind"],r["seed"]):r["final"] for r in training}
    assert len(models)==12
    if rays:
        second={(r["kind"],r["seed"]):r["final"] for r in load("models")}
        assert not integrated and len(second)==18
    lookup = {(r["scene"],r["arm"]):r for r in fields}
    metric = {(r["scene"],r["method"],r["seed"]):r for r in scores}
    total=264 if rays else 116 if integrated else 140
    assert len(lookup)==len(fields)==len(metric)==len(scores)==total
    for s in SCENES:
        g = [r for r in fields if r["scene"]==s]
        names = ("candidates","field","camera") if integrated else ("slots_sha","base_sha","old","slots")
        for key in ("features","sensor","track","writes","points","bytes",*names):
            assert len({x[key] for x in g})==1
        h = [r for r in scores if r["scene"]==s]
        for key in ("views","valid","r3_count","r7_count"):
            assert len({x[key] for x in h})==1
    for value in scores:
        r = lookup[value["scene"],value["arm"]]
        assert r["method"]==value["method"] and r["seed"]==value["seed"]
        assert value.get("key",value.get("map_id"))==r["map_id"]
        assert int(r["points"])*16+72==int(r["bytes"])
        if r["seed"]!="0":
            previous=r["method"].startswith("prev_")
            name=r["method"].removeprefix("prev_")
            bank=second if rays and not previous else models
            model=name if (name,r["seed"]) in bank else "joint"
            assert r["model" if integrated else "checkpoint"]==bank[model,r["seed"]]
        if integrated:
            assert r["applied"]==r["optical_cameras"] and int(r["born"])<=int(r["proposed"])
        else:
            assert (r["nonzero_new"],r["active_old"])==(value["admission"],value["active"])
        equal(sum(float(value[k+"_pct"]) for k in ("ok10","close","distant","miss")),100.)
        assert int(value["net"])==int(value["gained"])-int(value["harmed"])
        base = metric[value["scene"],"base","0"]
        equal((float(value["ok10_pct"])-float(base["ok10_pct"]))*int(value["valid"])/100,
              value["net"])
    stats = {}
    for avg in means:
        arm = avg["arm"]
        subset = [x for x in scores if x["method"]==arm]
        n = len(subset)//4
        assert n in (1,3) and len(subset)==int(avg["fields"])
        assert sum(int(x["views"]) for x in subset)==81*n
        assert sum(int(x["writes"]) for x in fields if x["method"]==arm)==n*(418 if which=="raw" else 399)
        for k in KEYS:
            equal(avg[k],mean(float(q[k]) for q in subset))
        stats[arm] = {k:sum(int(q[k]) for q in subset)/n for k in
                      ("gained","harmed","net","newly_missing","newly_seen","repaired_front","new_front")}
        for r in (3,7):
            for k in ("ok10","three_shape"):
                stats[arm][f"r{r}_{k}"] = sum(round(float(q[f"r{r}_{k}_pct"])*int(q[f"r{r}_count"])/100)
                                              for q in subset)/n
    contrasts = {}
    assert len(pairs)==len(means)-1 and {r["control"] for r in pairs}==set(stats)-{"joint"}
    for q in pairs:
        name = q["control"]
        d = {}
        for scene in SCENES:
            for k in SEEDS:
                a = metric[scene,"joint",k]
                b = metric.get((scene,name,k),metric.get((scene,name,"0")))
                d[scene,k] = {key:float(a[key])-float(b[key]) for key in KEYS}
        delta = {key:mean(u[key] for u in d.values()) for key in KEYS}
        for key,v in delta.items():
            equal(q[key],-v if key in FLIP and not (integrated or rays) else v)
        scene_means = {s:mean(d[s,k]["ok10_pct"] for k in SEEDS) for s in SCENES}
        seed_means = {k:mean(d[s,k]["ok10_pct"] for s in SCENES) for k in SEEDS}
        for s,v in scene_means.items():
            equal(q[s],v)
        for k,v in seed_means.items():
            equal(q["seed"+k],v)
        omitted = {s:mean(scene_means[t] for t in SCENES if t!=s) for s in SCENES}
        wins = sum(v["ok10_pct"]>0 for v in d.values())
        if not integrated:
            assert int(q["wins"])==wins
            equal(q["min_leave"],min(omitted.values()))
            equal(q["max_leave"],max(omitted.values()))
        tests = dict(mean=delta["ok10_pct"]>0., scenes=sum(v>0. for v in scene_means.values())>=3,
                     seeds=min(seed_means.values())>0., edge=delta["edge10_pct"]>=0., miss=delta["miss_pct"]<=0.)
        assert all(tests.values())==bool(int(q["passed" if integrated or rays else "passes"]))
        contrasts[name] = dict(raw_delta=delta,wins=wins,by_scene=scene_means,by_seed=seed_means,
                               leave_one_scene_out=omitted,checks=tests,passed=all(tests.values()))
    report=dict(fields=len(fields),readings=sum(int(r["views"]) for r in scores),
                counts_per_seed=stats,comparisons=contrasts)
    if rays:
        interactions=load("interaction")
        assert len(interactions)==12
        for q in interactions:
            for k in KEYS:
                def value(a):
                    return float(metric[q["scene"],a,q["seed"]][k])
                equal(q[k],(value("joint")-value("pose"))-(value("ray")-value("plain")))
        report["interaction"]={k:mean(float(q[k]) for q in interactions) for k in KEYS}
    return report


if __name__=="__main__":
    assert __debug__
    choice = sys.argv[1] if len(sys.argv)>1 else "v3ah"
    assert choice in ("v3ah","v3aq","v3au")
    root = Path(sys.argv[2]) if len(sys.argv)>2 else HOME/choice
    data = ({m:domains(root,m) for m in ("raw","fixed")} if choice=="v3aq" else domains(root,rays=choice=="v3au"))
    print(json.dumps(data,indent=2,allow_nan=False))
