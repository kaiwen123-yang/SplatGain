"""Check the finite absorption allocation, map identity and held-out gain or loss."""
from pathlib import Path
from statistics import mean
import json
from experiments.v3bd_audit import read,close
from experiments.v3ag_audit import SCENES
from experiments.v3bu_audit import MODES

ROOT=Path(__file__).resolve().parents[1]/"results/v3bv"
ACTIONS=("add","flank","alone","paired","strong","quarter","four","all")
SHAPES=("round","line","across")
ORDER=("center_prior",*(b+"_"+a for b in SHAPES for a in ACTIONS),"line_without_birth")


def audit():
    def tables(p):
        rows=read(p)
        q={(r["mode"],r["scene"],r["arm"]):r for r in rows}
        assert len(q)==len(rows)
        return q
    data=tables(ROOT/"scores.csv")
    maps=tables(ROOT/"maps.csv")
    old=tables(ROOT.parent/"v3bu/scores.csv")
    groups=read(ROOT/"summary.csv")
    assert len(groups)==104 and data.keys()==maps.keys() and len(maps)==416
    for m in MODES:
        for s in SCENES:
            first=data[m,s,"center_prior"]
            for a in ORDER:
                r=maps[m,s,a]
                q=data[m,s,a]
                p=maps[m,s,"center_prior"]
                assert all(p[k]==r[k] for k in ("original","poses","sensor","full","placement","proposed","bytes","points"))
                assert r["field"]==q["field"] and r["alias"]==q["alias"]
                assert q["table"]==data[m,s,q["alias"]]["table"]
                assert q["valid"]==first["valid"] and q["views"]==first["views"]
                assert int(q["net"])==int(q["gained"])-int(q["harmed"])
                close(int(q["net"]),(float(q["ok10_pct"])-float(first["ok10_pct"]))*int(q["valid"])/100.)
                for i in ("3","7"):
                    close(q["thin"+i],float(q["r"+i+"_count"])*float(q["r"+i+"_three_shape_pct"])/100.)
                if a in ("center_prior","round_add"):
                    prior=old[m,s,"center_prior" if a=="center_prior" else "center_add"]
                    assert q["field"]==prior["field"]
                    for k in ("ok10_pct","thin3","thin7","net","psnr"):
                        close(q[k],prior[k])
                if r["action"]!="all":
                    assert float(r["old_mass_removed"])<=float(r["grant"])*float(r["scale"])+1.e-10
                    assert float(r["linear"])<=float(r["relaxation"])+1.e-9
                assert int(r["added"])==(0 if a in ("line_without_birth","center_prior") else int(p["proposed"]))
            for k in ("changed","disabled","old_mass_removed","linear","grant"):
                close(maps[m,s,"line_without_birth"][k],maps[m,s,"line_paired"][k])
            for a in ACTIONS:
                close(maps[m,s,"line_"+a]["grant"],maps[m,s,"across_"+a]["grant"])
    fields=list(groups[0])[2:-5]
    for q in groups:
        v=[data[q["mode"],s,q["arm"]] for s in SCENES]
        for k in fields:
            close(q[k],mean(float(t[k]) for t in v))
        for k in ("net","gained","harmed","thin3","thin7"):
            assert int(q[k])==sum(int(t[k]) for t in v)
    controls={}
    for arm in ("line_add","line_paired","line_quarter","round_paired","round_quarter"):
        for comp in (("center_prior","line_add","line_flank","line_alone","line_without_birth",
                      "round_paired","across_paired","line_all") if arm=="line_paired" else ("center_prior",)):
            contrast={}
            for k in fields:
                sign=-1 if k in ("miss_pct","close_pct","mae_cm","lpips","r3_side_false_pct","r3_miss_pct","r7_miss_pct") else 1
                d=[float(data[m,s,arm][k])-float(data[m,s,comp][k]) for m in MODES for s in SCENES]
                contrast[k]=dict(change=mean(d),better=sum(sign*t>0 for t in d),worse=sum(sign*t<0 for t in d))
            controls[arm+"_vs_"+comp]=contrast
    return dict(fields=len(data),views=sum(int(q["views"]) for q in data.values()),
            fresh=sum(int(q["views"]) for q in data.values() if q["arm"]==q["alias"]),comparisons=controls)


if __name__=="__main__":
    assert __debug__
    print(json.dumps(audit(),allow_nan=False,indent=2))
