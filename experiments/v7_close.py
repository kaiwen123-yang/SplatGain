"""Read-only checks for matched edit budgets and naturally occurring camera errors."""
import argparse
import json
import math
import os
from pathlib import Path
from statistics import mean

from experiments.v7_results import (TUM,COR,TRIALS,PANEL,PUBLIC,read,sha,verify_group,maps)
from experiments.v7_compare import assay,MIX
from experiments.v7_verify import TRACKED

MODELS=("first","second","third","fourth")
STEPS=("original","graph","photo","combination")
ARMS=("decline","random","geometry",*(f"{x}_{a}_{j}"for x in ("B","D")for a in MIX for j in TRIALS))
METRICS=("ate_rmse_m","rpe_translation_rmse_m","rpe_rotation_rmse_rad","translation_mm","rotation_deg")


def mocap(d,root):
    scenes=TUM+TRACKED
    actors=(*STEPS,*(f"{x}_{a}_{j}"for x in MODELS for a in MIX for j in TRIALS))
    table=read(d/"mocap.csv")
    records={(r["scene"],r["arm"]):r for r in table}
    assert len(records)==len(table)==len(scenes)*52
    if root:
        verify_group(root,"mocap",14)
        assert table==[t for s in scenes for t in read(d/f"mocap_{s}.csv")]
    for s in scenes:
        ref=records[s,"original"]
        assert int(ref["writes"])>=int(ref["referenced"])>=3
        assert float(ref["translation_mm"])==0 and abs(float(ref["rotation_deg"]))<1.e-5
        if root:
            folder=root/"mocap"/s
            seal=json.loads((folder/"seal.json").read_text())
            assert seal==dict(scene=s,file=sha(folder/"poses.npz"),observations=int(ref["writes"]),groups=52)
        for a in actors:
            q=records[s,a]
            assert all(q[k]==ref[k]for k in ("writes","referenced"))
            assert all(math.isfinite(float(q[k]))and float(q[k])>=0 for k in METRICS)
        print(s,ref["writes"],ref["referenced"])
    for group in (TUM,TRACKED,scenes):
        def get(g,a):
            return [records[s,k]for s in g for k in ((a,)if a in STEPS else tuple(a+"_"+str(t)for t in TRIALS))]
        def vals(g,a):
            return [mean(float(t[k])for t in get(g,a))*scale for k,scale in zip(METRICS,(1000,1000,180/math.pi,1,1))]
        for a in (*STEPS,*(f"{x}_{k}"for x in MODELS for k in MIX)):
            wins=[sum(vals((s,),a)[i]<vals((s,),"original")[i]for s in group)for i in range(3)]
            print(len(group),a,*[round(x,6)for x in vals(group,a)],wins)


def equal(d,root):
    maps(d,root,"equal",ARMS)
    assay(d,"equal",root)
    for m in ("direct","prior"):
        data=read(d/("equal_"+m+"_maps.csv"))
        scores={(t["scene"],t["arm"]):t for t in read(d/("equal_"+m+".csv"))}
        for s in PANEL:
            if s in COR and not root:
                continue
            items=[q for q in data if q["scene"]==s]
            if root:
                src=root/"equal"/m/"maps"/s
                items=json.loads((src/"sealed.json").read_text())
            assert [q["arm"]for q in items]==list(ARMS)
            for key in ("initial","points","size","options_old","options_new","old","new"):
                assert len({v[key]for v in items})==1
            first=items[0]
            for k in ("old","new"):
                assert int(first["options_"+k])//4==int(first[k])>0
            assert all(q["model"]=="none"for q in items[:3])
            for q in items[3:]:
                batch,k,j=q["arm"].split("_")
                training=read(d/("anchor_training.csv"if batch=="B"else "material_training.csv"))
                trained,=[v for v in training if v["kind"]==k and v["seed"]==j]
                assert q["model"]==trained["weights"]and len(q["model"])==64
            if root:
                import numpy as np
                from splatgain.v5_wire import decode
                a=decode((src/"decline.sgx").read_bytes())
                n=len(a)-int(first["new"])
                assert not a[n:,10].any()
                for name in ARMS[1:]:
                    b=decode((src/(name+".sgx")).read_bytes())
                    assert np.array_equal(a[:n,:10],b[:n,:10])and np.array_equal(a[:n,11:],b[:n,11:])
                    diff=np.rint((a[:n,10]-b[:n,10])*255.)
                    assert (diff==16).sum()==int(first["old"])and np.isin(diff,[0,16]).all()
                    assert np.all(np.rint(b[n:,10]*255.)==96)
        for group in (PANEL[:16],COR):
            for a in ("random","geometry",*(x+"_"+k for x in ("B","D")for k in MIX)):
                arms=(a,) if a in ARMS else tuple(a+"_"+str(t)for t in TRIALS)
                gains=[[sum(int(scores[s,k][metric])-int(scores[s,"decline"][metric])for s in group)for k in arms]
                       for metric in ("ok10","ok2","miss","close","harmed")]
                print(m,len(group),a,*[round(mean(row),2)for row in gains],gains[0])


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--live",action="store_true")
    p.add_argument("--part",choices=("mocap","equal","isolated"),required=True)
    arg=p.parse_args()
    root=Path(os.environ["SG_RUN"])if arg.live else None
    d=root/"results" if root else PUBLIC
    if arg.part=="isolated":
        from experiments.v7_tally import cold
        cold(d,root,"isolated")
    else:
        {"mocap":mocap,"equal":equal}[arg.part](d,root)
