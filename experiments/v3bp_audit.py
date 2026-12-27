"""Recalculate paired changes using only non-reversible fold summaries."""
from pathlib import Path
import json
from experiments.v3bd_audit import read,close

ROOT=Path(__file__).resolve().parents[1]/"results/v3bp"
METRICS=("ok2_pct","ok10_pct","miss_pct","close_pct","edge10_pct","psnr","ssim","lpips",
         "r3_ok10_pct","r3_side_false_pct","r3_three_shape_pct","r7_three_shape_pct")
LOWER=("miss_pct","close_pct","lpips","r3_side_false_pct")


def audit(root=ROOT):
    groups=read(root/"folds.csv")
    write=read(root/"actions.csv")
    total=read(root/"corridor.csv")
    prior=read(ROOT.parent/"v3as/corridor.csv")[0]
    assert len(total)==len({q["arm"] for q in total})==9
    assert len(write)==len(groups)==27
    assert set(write[0]).isdisjoint(("inputs","cameras","track","field","model","poses"))
    reference={q["fold"]:q for q in groups if q["arm"]=="none"}
    assert set(reference)=={"1","2","3"}
    for fold,r in reference.items():
        a=[x for x in write if x["fold"]==fold]
        assert len(a)==9 and len({(x["bytes"],x["points"]) for x in a})==1
        for key in METRICS:
            assert r[key]!=""
    assert total[0]["arm"]==prior["arm"]=="none"
    for k in METRICS:
        close(total[0][k],prior[k])
    result={}
    for q in total:
        name=q["arm"]
        rows=[r for r in groups if r["arm"]==name]
        assert {r["fold"] for r in rows}==set(reference)
        assert (int(q["views"]),int(q["valid"]),int(q["absent"]))==(1158,182225898,6)
        for r in [q,*rows]:
            ref=total[0] if r is q else reference[r["fold"]]
            assert r["valid"]==ref["valid"] and r["views"]==ref["views"]
            assert int(r["net"])==int(r["gained"])-int(r["harmed"])
            close((float(r["ok10_pct"])-float(ref["ok10_pct"]))*int(r["valid"])/100.,int(r["net"]))
            close(sum(float(r[k]) for k in ("ok10_pct","close_pct","distant_pct","miss_pct")),100.)
        for k in ("views","valid","absent","hits","net","gained","harmed","repaired_front","lost_front",
                  "newly_missing","newly_seen","new_front","r3_count","r3_flank_count","r7_count"):
            assert int(q[k])==sum(int(r[k]) for r in rows)
        deltas={}
        for k in METRICS:
            if k not in ("edge10_pct","psnr"):
                weight={"ssim":"views","lpips":"views","r3_ok10_pct":"r3_count","r3_side_false_pct":"r3_flank_count",
                       "r3_three_shape_pct":"r3_count","r7_three_shape_pct":"r7_count"}.get(k,"valid")
                close(q[k],sum(float(r[k])*int(r[weight]) for r in rows)/int(q[weight]))
            by_fold={r["fold"]:float(r[k])-float(reference[r["fold"]][k]) for r in rows}
            deltas[k]=dict(overall=float(q[k])-float(total[0][k]),
                wins=sum(v*(-1 if k in LOWER else 1)>0. for v in by_fold.values()),folds=by_fold)
        result[name]=dict(net=int(q["net"]),affected=int(q["gained"])+int(q["harmed"]),measures=deltas)
    return dict(actions=len(write),fold_receipts=len(groups),logical_reads=sum(int(q["views"]) for q in total),
                contrasts=result)


if __name__=="__main__":
    assert __debug__
    print(json.dumps(audit(),indent=2,allow_nan=False))
