"""Paired quantized phase interventions with fixed degrees of freedom."""
import json
from pathlib import Path
from statistics import mean
from experiments.v3bd_audit import read,close
from experiments.v3ag_audit import SCENES

ROOT=Path(__file__).resolve().parents[1]/"results/v3bq"
ARMS=("base","one","repeated","quad","other","corners","uncalibrated","sequential",
      "reverse","full","tint","tint_quad","tint_full","two_sweeps")
MODES=("raw","bk_bearing","bn_direct")
SYSTEM=("compact","au4")


def verify():
    def key(r):
        return r["mode"],r["scene"],r["system"],r["arm"]
    fields=read(ROOT/"maps.csv")
    table=read(ROOT/"scores.csv")
    source={key(r):r for r in fields}
    scores={key(r):r for r in table}
    assert len(fields)==len(table)==len(source)==len(scores)==336
    assert sum(int(r["views"]) for r in table)==6804 and scores.keys()==source.keys()
    all_inputs={(m,s,a) for m in MODES for s in SCENES for a in SYSTEM}
    means=read(ROOT/"summary.csv")
    assert len(means)==84
    metrics=list(means[0])[4:]
    for q in means:
        data=[scores[q["mode"],s,q["system"],q["arm"]] for s in SCENES]
        for k in metrics:
            close(q[k],mean(float(r[k]) for r in data))
        assert int(q["net"])==sum(int(r["net"]) for r in data)
    for m,s,a in sorted(all_inputs):
        ref=scores[m,s,a,"base"]
        base=source[m,s,a,"base"]
        prev=ROOT.parent/("v3bn" if m=="bn_direct" else "v3bk")
        original,=[q for q in read(prev/"scores.csv") if q["scene"]==s and
                     q["mode"]==m.split("_")[-1] and q["arm"]==a]
        assert ref["field"]==base["source"]==original["map_id"]
        for name in ARMS:
            p=source[m,s,a,name]
            q=scores[m,s,a,name]
            assert p["field"]==q["field"] and ref["valid"]==q["valid"]
            assert all(p[k]==base[k] for k in ("source","points","bytes","sensor","full","poses","writes","lib"))
            assert int(p["phases"])==int(p["group"])*int(p["updates"])
            diff=(float(q["ok10_pct"])-float(ref["ok10_pct"]))*int(q["valid"])/100.
            close(diff,q["net"])
            assert int(q["net"])==int(q["gained"])-int(q["harmed"])
            if name.startswith("tint"):
                assert p["changed_opacity"]==p["changed_width"]=="0"
                assert all(q[k]==ref[k] for k in metrics if k not in ("psnr","lpips","ssim"))
                assert int(q["gained"])==int(q["harmed"])==0
        for k in ("ok10_pct","edge10_pct","psnr","r3_ok10_pct","r7_three_shape_pct"):
            close(ref[k],original[k])
    comparisons={}
    for left,right in (("quad","base"),("quad","one"),("quad","full"),("quad","uncalibrated"),
                       ("other","full"),("corners","full"),("one","full"),("tint","tint_full"),
                       ("tint_quad","tint_full"),("tint_quad","tint"),("tint_quad","base"),
                       ("sequential","repeated"),("reverse","sequential"),("two_sweeps","base")):
        quantity={}
        for k in metrics:
            delta={q:float(scores[*q,left][k])-float(scores[*q,right][k]) for q in sorted(all_inputs)}
            sign=-1 if k in ("close_pct","distant_pct","miss_pct","mae_cm","r3_side_false_pct","lpips") else 1
            cells=[mean(v for (d,_,b),v in delta.items() if d==m and b==a) for m in MODES for a in SYSTEM]
            quantity[k]=dict(change=mean(delta.values()),mae=mean(abs(v) for v in delta.values()),
                max_abs=max(map(abs,delta.values())),wins=sum(sign*v>0 for v in delta.values()),
                ties=sum(v==0. for v in delta.values()),mean_wins=sum(v*sign>0 for v in cells))
        comparisons[left+"_vs_"+right]=quantity
    return dict(inputs=len(all_inputs),fields=len(table),views=sum(int(q["views"]) for q in table),
                comparisons=comparisons)


if __name__=="__main__":
    assert __debug__
    print(json.dumps(verify(),indent=2,allow_nan=False))
