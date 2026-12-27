"""Recompute the two cold batches together without treating repeats as new rooms."""
from itertools import product
from statistics import mean, median
import json
from experiments.system_sensitivity import ROOT, read, contrast, QUALITY, SCENES, LOWER


def study():
    data={}
    for n,name in enumerate(("paired","repeat")):
        folder=ROOT/"v3bm"/name
        table=read(folder/"raw_scores.csv")
        assert len(table)==144
        for r in table:
            k=(r["scene"],r["arm"],int(r["rep"])+3*n)
            assert k not in data
            data[k]=r
    arms=sorted({k[1] for k in data})
    assert len(data)==288 and len(arms)==12 and len(SCENES)==4
    matched=0
    for s,a,i in product(SCENES,arms,range(3)):
        r,t=data[s,a,i],data[s,a,i+3]
        for name in ("scene","rep","order","arm","mapper","tracker","params","sensor","camera","track","writes","views","valid"):
            assert r[name]==t[name], (s,a,i,name)
        matched+=r["map_id"]==t["map_id"]
    chosen=("prepared","packed","replace","five","compact","go")
    shared={}
    blocks={}
    for s,j in product(SCENES,range(6)):
        blocks[s,j]={}
        for a in chosen:
            q=data[s,a,j]
            blocks[s,j][a]=dict(seconds=float(q["process_s"]), **{k:float(q[k]) for k in (*QUALITY,"close_pct")})
    samples=[[blocks[s,j] for s,j in zip(SCENES,u,strict=True)] for u in product(range(6),repeat=4)]
    all_six=[[blocks[s,j] for s in SCENES] for j in range(6)]
    summary={}
    for a in chosen:
        per_scene={s:[blocks[s,j][a] for j in range(6)] for s in SCENES}
        stats={k:mean(mean(r[k] for r in q) for q in per_scene.values()) for k in (*QUALITY,"close_pct")}
        stats["median_sum"]=sum(median(r["seconds"] for r in q) for q in per_scene.values())
        stats["cpu_sum"]=sum(median(float(data[s,a,j]["cpu_s"]) for j in range(6)) for s in SCENES)
        stats["nvml_mib"]=max(float(data[s,a,j]["peak_mib"]) for s,j in product(SCENES,range(6)))
        summary[a]=stats
        pairs=[(data[s,a,j],data[s,"go",j]) for s,j in product(SCENES,range(6))]
        def solo(r):
            return float(r["other_peak_mib"])==0
        shared[a]=dict(clean_pairs=sum(solo(r) and solo(t) for r,t in pairs),
                       clean_scenes=sorted({r["scene"] for r,t in pairs if solo(r) and solo(t)}),
                       peak_no_larger=sum(float(r["peak_mib"])<=float(t["peak_mib"]) for r,t in pairs),
                       time_10=sum(float(r["process_s"])*10<=float(t["process_s"]) for r,t in pairs))
        clean={s:[(u,v) for u,v in pairs if u["scene"]==s and solo(u) and solo(v)] for s in SCENES}
        if all(clean.values()):
            def cost(i):
                return sum(median(float(q[i]["process_s"]) for q in rows) for rows in clean.values())
            shared[a]["clean_ratio"]=cost(1)/cost(0)
            shared[a]["clean_counts"]={s:len(q) for s,q in clean.items()}
            shared[a]["clean_signed"]={k:mean(mean((float(u[k])-float(v[k]))*(-1 if k in LOWER else 1)
                for u,v in rows) for rows in clean.values()) for k in (*QUALITY,"close_pct")}
    for stat in summary.values():
        stat["ratio"]=summary["go"]["median_sum"]/stat["median_sum"]
    return dict(matched=144,identical_maps=matched,paired_draw=contrast(samples,chosen),
                whole=contrast(all_six,chosen),summary=summary,process_pairs=shared)


if __name__=="__main__":
    assert __debug__
    print(json.dumps(study(),indent=2,allow_nan=False))
