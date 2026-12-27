"""Recompute the moving-sequence aggregates across sensor pose solvers."""
from pathlib import Path
import csv
import json
import math
from statistics import mean

ROOT=Path(__file__).resolve().parents[1]/"results"


def read(p):
    with p.open(encoding="utf8") as f:
        return list(csv.DictReader(f))


def audit(root=ROOT):
    banks={}
    for version in ("v3ar","v3ay","v3bb"):
        data=root/version
        rows=read(data/"cases.csv")
        records=read(data/"fields.csv")
        sums=read(data/"summary.csv")
        assert len(rows)==len(records)==9*(8 if version=="v3ar" else 9)
        fields={(r["arm"],r["cut"]):r for r in records}
        assert len(fields)==len(rows)
        cycles={}
        for q in rows:
            base=fields[q["arm"],q["cut"]]
            assert base.items()<=q.items()
            if version!="v3ar":
                a=banks["v3ar"]["before",q["cut"]]
                assert all(q[k]==a[k] for k in ("sensor","writes","valid","views","last","points","bytes","r3_count","r7_count"))
            assert int(q["bytes"])==72+16*int(q["points"])
            assert int(q["writes"])==(430 if q["cut"]=="full" else int(q["cut"]))
            assert abs(sum(float(q[k]) for k in ("ok10_pct","close_pct","distant_pct","miss_pct"))-100.)<1.e-8
            cycles[q["arm"],q["cut"]]=q
        banks[version]=cycles
        for r in sums:
            v=[q for q in rows if q["arm"]==r["arm"] and (q["cut"]=="full")== (r["domain"]=="full")]
            assert len(v)==(1 if r["domain"]=="full" else 8)
            assert int(r["views"])==(436 if r["domain"]=="full" else 62)
            for key in ("valid","hits","views","r3_count","r7_count","r3_flank_count","r7_flank_count"):
                assert int(r[key])==sum(int(q[key]) for q in v)
            for key in ("ok10_pct","ok2_pct","close_pct","miss_pct","distant_pct","r3_ok10_pct",
                        "r7_ok10_pct","r3_side_false_pct","r7_side_false_pct","r3_three_shape_pct","r7_three_shape_pct"):
                den="valid" if not key.startswith("r") else key[:2]+("_flank_count" if "side" in key else "_count")
                num=sum(round(float(q[key])*int(q[den])/100.) for q in v if q[key])
                assert math.isclose(num*100./int(r[den]),float(r[key]),abs_tol=1.e-7)
            for k,den in (("ssim","views"),("lpips","views"),("mae_cm","hits")):
                pooled=sum(float(q[k])*int(q[den]) for q in v)/int(r[den])
                assert abs(pooled-float(r[k]))<1.e-7
            power=sum(10.**(-float(q["psnr"])/10.)*int(q["views"]) for q in v)/int(r["views"])
            assert abs(-10.*math.log10(power)-float(r["psnr"]))<1.e-7
    names=[("v3ar","before"),("v3ar","adjacent"),("v3ay","isotropic"),("v3ay","firm"),
           ("v3bb","bearing"),("v3bb","paired"),("v3bb","unadjusted")]
    differences={}
    for old,new in ((names[0],names[2]),(names[1],names[2]),(names[2],names[4]),
                    (names[5],names[4]),(names[6],names[4])):
        key="/".join(new)+"_minus_"+"/".join(old)
        delta={}
        for (a,t),q in banks[new[0]].items():
            if a==new[1]:
                ref=banks[old[0]][old[1],t]
                delta[t]=float(q["ok10_pct"])-float(ref["ok10_pct"])
        full=delta.pop("full")
        differences[key]=dict(windows=delta,wins=sum(v>0. for v in delta.values()),equal_mean=mean(delta.values()),
                         minimum_omission=min(mean(t for i,t in delta.items() if i!=x) for x in delta),full=full)
    return dict(new_maps=sum(len(banks[k]) for k in ("v3ay","v3bb")),
                new_views=sum(int(q["views"]) for v in ("v3ay","v3bb") for q in banks[v].values()),
                comparisons=differences)


if __name__=="__main__":
    assert __debug__
    print(json.dumps(audit(),indent=2,allow_nan=False))
