"""Check all calibration surfaces, their fixed masks, timing scope, identities and model sizes."""
import argparse
from pathlib import Path
import json
import os
from statistics import mean
from experiments.v7_results import PUBLIC,read,sha,verify_group
from experiments.v7_owner_check import INNER,KINDS

PROFILES=("main","care","strong","sharp","release")
ACTORS=(*KINDS,"local")
FLAGS=("fixed","mute","permute","nocross","noimage","uniform")
ARMS=("protected","candidate","project","color",
      *(f"{a}_{k}"for a in (*ACTORS,"analytic")for k in PROFILES),
      *(a+"_locked"for a in ACTORS),*(a+"_main"for a in FLAGS),
      *("joint_"+a for a in ("norigid","noold","nonew","noactor","roll")))


def validate_scores(rows,scenes,arms):
    index={(t["scene"],t["arm"]):t for t in rows}
    assert len(index)==len(rows)==len(scenes)*len(arms)
    for s in scenes:
        ref=index[s,"protected"]
        for a in arms:
            t=index[s,a]
            assert t["views"]=="6"and t["lost"]=="0"
            for key in ("channels","valid","edge","obj3_n","obj7_n","object_n","ring_n","r3_n","r7_n"):
                assert t[key]==ref[key]
            assert int(t["valid"])==sum(int(t[k])for k in ("ok10","miss","close","distant"))
            assert int(t["net"])==int(t["gained"])-int(t["harmed"])==int(t["ok10"])-int(ref["ok10"])
            for tag in ("object_","ring_"):
                assert int(t[tag+"n"])==sum(int(t[tag+k])for k in ("ok10","near","far","missed"))
                assert 0<=int(t[tag+"ok2"])<=int(t[tag+"ok10"])
            for r in ("3","7"):
                assert 0<=int(t["obj"+r+"_hit"])<=int(t["obj"+r+"_n"])
                for prefix in ("pattern","flat"):
                    z=prefix+r+"_"
                    val=lambda k:int(t[z+k])
                    assert t[z+"n"]==ref[z+"n"] and t[z+"reference"]==ref[z+"intact"]
                    assert val("reference")+val("healed")-val("damaged")==val("intact")
                    assert val("intact")+val("hole")<=val("n")
    return index


def summary(rows,arms):
    for a in arms:
        q=[t for t in rows if t["arm"]==a]
        def sm(k):
            return sum(int(t[k])for t in q)
        def avg(k):
            return round(mean(float(t[k])for t in q),5)
        def rate(k):
            return round(100*sm("object_"+k)/max(1,sm("object_n")),4)
        print(a,sm("obj3_hit"),sm("obj7_hit"),rate("ok10"),rate("ok2"),sm("pattern3_damaged"),
            sm("pattern3_healed"),sm("flat3_damaged"),sm("ring_near"),
            *[avg(k)for k in ("ok10_pct","ok2_pct","miss_pct","close_pct","psnr","ssim","lpips")])


def check(d,root):
    raw=read(d/"inner_scores.csv")
    scores=validate_scores(raw,INNER,ARMS)
    records=read(d/"inner_maps.csv")
    inputs={r["scene"]:r for r in read(d/"object_train_features.csv")}
    tables={(r["scene"],r["arm"]):r for r in records}
    assert len(records)==len(tables)==len(scores)
    if root:
        verify_group(root,"own_inner",8)
        from experiments.v7_owner import verify
        models={k:verify(k,11)[0]["weights"]for k in ACTORS}
        assert raw==[t for s in INNER for t in read(d/("inner_"+s+".csv"))]
    for s in INNER:
        if root:
            folder=root/"object_study"/"inner"/"maps"/s
            assert [{k:str(z)for k,z in r.items()} for r in json.loads((folder/"sealed.json").read_text())]==[tables[s,a]for a in ARMS]
        for a in ARMS:
            t=tables[s,a]
            assert t["source"]==inputs[s]["field_sha"]
            if a in ("protected","candidate"):
                assert t["field"]==inputs[s][a+"_sha"]
            assert 0<=int(t["shrunk"])<=int(t["possible"])<=int(t["opening"])
            assert int(t["size"])==72+20*int(t["points"])
            if a.endswith("_locked")or a.startswith("analytic_"):
                assert t["points"]==inputs[s]["candidate"]
            if root:
                assert sha(folder/(a+".sgx"))==t["field"]
                actor=a.split("_")[0]
                assert t["model"]==(models[actor] if actor in ACTORS else models["joint"]if actor in FLAGS else "none")
    summary(raw,ARMS)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--live",action="store_true")
    arg=p.parse_args()
    root=Path(os.environ["SG_RUN"]) if arg.live else None
    check(root/"results"if root else PUBLIC,root)
