"""Audit front absorption experiments and the contrast-specific false-positive counters."""
import argparse
import json
import math
import os
from pathlib import Path
from statistics import mean
from experiments.v7_results import PUBLIC,read,sha,verify_group,subset
from experiments.v7_compare import assay,SCENES

PROBES=SCENES+("1_desk","cables_1")
STEPS=(48,144,288)
BRANCHES="rgbd redepth thickness joint relative strict force shuffle all pure original".split()
ARMS=["input","enriched",*(a+"_"+str(j)for a in BRANCHES for j in STEPS)]


def check(d,root):
    rows=read(d/"peel.csv")
    assert len(rows)==len(PROBES) and {t["scene"]for t in rows}==set(PROBES)
    ref={t["scene"]:t["field"]for t in read(d/"products_direct_maps.csv")if t["arm"]=="protected"}
    if root:
        verify_group(root,"peel",6)
    for t in rows:
        s=t["scene"]
        assert t["initial"]==ref[s]
        assert int(t["pixels"])>=int(t["candidate"])>=int(t["known"])==sum(int(t[k])for k in ("rear","front","uncertain"))
        assert 0<=sum(int(t[k])for k in ("against","support","missing"))<=int(t["rear"])
        if root:
            folder=root/"peel"/s
            assert sha(folder/"observed.pt")==t["file"]
            assert {k:str(v) for k,v in json.loads((folder/"seal.json").read_text()).items()}==t
        print(s,t["known"],t["rear"],t["against"],t["missing"])
    return ref


def seams(d,root,stage,arms):
    name="seams_"+stage
    raw=read(d/(name+".csv"))
    if root:
        verify_group(root,name,4)
        assert raw==[t for s in SCENES for t in read(d/(name+"_"+s+".csv"))]
    records={(t["scene"],t["radius"],t["arm"]):t for t in raw}
    assert len(records)==len(raw)==len(SCENES)*len(arms)*2
    for s in SCENES:
        for r in ("3","7"):
            ref=records[s,r,"input"]
            for p in ("pattern_","flat_"):
                for a in arms:
                    rec=records[s,r,a]
                    value=lambda k:int(rec[p+k])
                    assert rec[p+"n"]==ref[p+"n"] and value("reference")==int(ref[p+"intact"])
                    assert value("reference")-value("damaged")+value("healed")==value("intact")
                    assert value("hole")+value("intact")<=value("n")
                    assert max(value("ridge"),value("deep"),value("hole"))<=value("n")
    return records


def reveal(d,root):
    ref=check(d,root)
    subset(d,root,"reveal",PROBES,("direct",),len(ARMS))
    assay(d,"reveal",root)
    raw=read(d/"reveal_direct_maps.csv")
    meta={(v["scene"],v["arm"]):v for v in raw}
    for s in PROBES:
        assert meta[s,"input"]["field"]==ref[s]
        for a in ARMS:
            r=meta[s,a]
            assert r["source"]==ref[s]
            assert int(r["size"])==72+20*int(r["points"])
            assert int(r["points"])==int(r["extra"])+int(meta[s,"input"]["points"])
            if a not in ("input","enriched"):
                expected=0 if a.split("_")[0]in ("pure","original")else int(meta[s,"enriched"]["extra"])
                assert int(r["extra"])==expected and math.isfinite(float(r["loss"])) and float(r["seconds"])>0
        for k in BRANCHES:
            vals=[float(meta[s,k+"_"+str(i)]["seconds"])for i in STEPS]
            assert vals==sorted(vals)
    negatives=seams(d,root,"reveal",ARMS)
    t=read(d/"reveal_direct.csv")
    for a in ARMS:
        pos=[v for v in t if v["arm"]==a and v["scene"]in SCENES]
        neg=[negatives[s,"3",a]for s in SCENES]
        print(a,*[round(mean(float(v[k])for v in pos),5)for k in ("ok10_pct","ok2_pct","miss_pct","close_pct","psnr","ssim","lpips")],
             *[sum(int(v[k])for v in pos)for k in ("obj3_hit","obj7_hit")],
             *[sum(int(v["pattern_"+k]) for v in neg)for k in ("n","intact","damaged","healed","ridge","deep")])


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--live",action="store_true")
    p.add_argument("--peel-only",action="store_true")
    opt=p.parse_args()
    root=Path(os.environ["SG_RUN"])if opt.live else None
    (check if opt.peel_only else reveal)(root/"results"if root else PUBLIC,root)
