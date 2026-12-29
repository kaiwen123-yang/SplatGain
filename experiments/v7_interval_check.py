"""Read-only checks for conditional optical-depth feasibility, coverage and false openings."""
import argparse
import json
import math
import os
from pathlib import Path
from statistics import mean
from experiments.v7_results import PUBLIC,read,sha,verify_group,subset
from experiments.v7_compare import assay,SCENES
from experiments.v7_reveal_check import PROBES,seams

BRANCHES="interval veto both depth cross solid precise hard scramble lock fixedcross surface stable plain".split()
STEPS=(16,48,144)
ARMS=["input","strict","rgbd",*(k+"_"+str(j)for k in BRANCHES for j in STEPS)]


def tracking(d,root):
    rows=read(d/"tracking_support.csv")
    assert len(rows)==len(PROBES) and {t["scene"]for t in rows}==set(PROBES)
    refs={q["scene"]:q for q in read(d/"peel.csv")}
    if root:
        verify_group(root,"tracking_support",6)
    for rec in rows:
        s=rec["scene"]
        n=lambda k:int(rec[k])
        assert n("pixels")==int(refs[s]["known"])and n("pixels")>=n("through")
        assert max(n("patterns"),n("bright"))<=n("protected")<=n("patterns")+n("bright")
        assert n("safe")<=n("open")<=n("through")and n("safe")+n("protected")<=n("through")
        if root:
            assert rec["source"]==sha(root/"peel"/s/"seal.json")
            assert rec["file"]==sha(root/"tracking_support"/s/"track.pt")
            assert {k:str(v)for k,v in json.loads((root/"tracking_support"/s/"seal.json").read_text()).items()}==rec
        print(s,n("through"),n("protected"),n("safe"))
    return {q["scene"]:q for q in rows}


def check(d,root):
    stats=tracking(d,root)
    subset(d,root,"interval",PROBES,("direct",),len(ARMS))
    assay(d,"interval",root)
    old={(q["scene"],q["arm"]):q for q in read(d/"reveal_direct_maps.csv")}
    new={(q["scene"],q["arm"]):q for q in read(d/"interval_direct_maps.csv")}
    tests=seams(d,root,"interval",ARMS)
    prev={(q["scene"],q["arm"],q["radius"]):q for q in read(d/"seams_reveal.csv")}
    for s in PROBES:
        for a,b in (("input","input"),("rgbd","rgbd_144"),("strict","strict_144")):
            assert new[s,a]["field"]==old[s,b]["field"]
            if s in SCENES:
                for r in ("3","7"):
                    x=tests[s,r,a]
                    assert all(v==prev[s,b,r][k]for k,v in x.items()if k!="arm")
        n=lambda k:int(stats[s][k])
        for a in BRANCHES:
            series=[new[s,f"{a}_{j}"]for j in STEPS]
            assert all(len({q[k]for q in series})==1 for k in ("points","source","active","attempts"))
            assert all(float(q["seconds"])>0 and math.isfinite(float(q["loss"]))for q in series)
            t=series[0]
            assert t["source"]==old[s,"input"]["field"]
            assert t["points"]==old[s,"input"if a=="plain"else "enriched"]["points"]
            assert 0<int(t["active"])<=int(t["points"])
            assert 0<=int(t["attempts"])<=n("through")
            if a=="interval":
                assert int(t["attempts"])==n("through")
            elif a in ("veto","both","precise","scramble","lock"):
                assert int(t["attempts"])==n("through")-n("protected")
            elif a in ("cross","fixedcross","surface","stable","plain"):
                assert int(t["attempts"])==n("safe")
    rows=read(d/"interval_direct.csv")
    for a in ARMS:
        r=[q for q in rows if q["arm"]==a and q["scene"]in SCENES]
        t=[tests[s,"3",a]for s in SCENES]
        print(a,*[round(mean(float(v[k])for v in r),6)for k in ("ok10_pct","ok2_pct","miss_pct","close_pct","psnr")],
            *[sum(int(v[k])for v in r)for k in ("obj3_hit","obj7_hit")],
            *[sum(int(v[k])for v in t)for k in ("pattern_n","pattern_intact","pattern_damaged","flat_damaged")])


if __name__=="__main__":
    cli=argparse.ArgumentParser()
    cli.add_argument("--live",action="store_true")
    cli.add_argument("--tracking-only",action="store_true")
    opt=cli.parse_args()
    root=Path(os.environ["SG_RUN"])if opt.live else None
    (tracking if opt.tracking_only else check)(root/"results"if root else PUBLIC,root)
