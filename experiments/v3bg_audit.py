"""Standard library recheck of the angular sweep, including all abstentions."""
from pathlib import Path
from itertools import product
from math import isclose
from statistics import mean
import csv
import json

ROOT=Path(__file__).resolve().parents[1]/"results/v3bg"
METHODS=("prior","erase","round","weak","pixel","physical")
LEVELS=("sensor","rough","jitter")


def read(name):
    with (ROOT/(name+".csv")).open(encoding="utf8",newline="") as f:
        return list(csv.DictReader(f))


def close(a,b):
    assert isclose(float(a),float(b),abs_tol=1.e-8,rel_tol=1.e-11),(a,b)


def inspect():
    registry=read("schedule")
    expected=set(product((8,17,31,53),(0,23,49,74,90),(0,26),(1250,2150),LEVELS))
    def key(r):
        return tuple(int(r[t]) for t in ("width_mm","angle","tilt","distance_mm"))+(r["condition"],)
    assert {key(r) for r in registry if int(r["width_mm"])}==expected
    assert len({r["scene"] for r in registry})==len(registry)==252
    maps=read("maps")
    cases=read("cases")
    idx={(q["scene"],q["arm"]):q for q in cases}
    assert len(idx)==len(cases)==len(maps)==1512
    official={(x["scene"],x["arm"]):x for x in maps}
    assert idx.keys()==official.keys()
    for q in registry:
        scene=q["scene"]
        items=[official[scene,a] for a in METHODS]
        assert q["methods"].split()==list(METHODS)
        assert len({r["active"] for r in items if r["arm"]!="erase"})==1
        assert all(len({r[k] for r in items})==1 for k in
               ("code","sensor","camera","points","parent","float_bytes","edited","slots"))
        assert items[0]["code"]==q["code"]
        assert int(items[0]["float_bytes"])==56*int(items[0]["points"])
        if q["condition"]=="rough":
            other=official[scene.replace("_rough","_jitter"),"prior"]
            assert items[0]["sensor"]==other["sensor"] and items[0]["camera"]!=other["camera"]
        for arm in METHODS:
            x=idx[scene,arm]
            m=official[scene,arm]
            assert x["views"]==q["queries"]=="6" and m["writes"]==q["writes"]=="36"
            assert all(x[k]==m[k] for k in ("scene","arm","source","field","slots","edited"))
            assert key(q)==key(x)
            alias=idx[scene,x["source"]]
            assert x["field"]==alias["field"] and x["table"]==alias["table"]
            if not int(x["edited"]):
                assert alias["arm"]=="prior"
            v=int(x["valid"])
            assert int(x["fore"])+int(x["back"])==v==6*640*480
            close(100.*(int(x["fore_ok"])+int(x["back_ok"]))/v,x["ok10_pct"])
            close((float(x["ok10_pct"])-float(idx[scene,"prior"]["ok10_pct"]))*v/100,int(x["net"]))
            assert int(x["net"])==int(x["gained"])-int(x["harmed"])
            assert int(x["rows"])==486*int(bool(int(x["width_mm"])))
            assert 0<=int(x["three"])<=min(int(x[k]) for k in ("axis","sides","resolvable"))<=int(x["rows"])
            for k,d in (("three","rows"),("axis","rows"),("sides","rows"),("fore_ok","fore"),
                        ("back_ok","back"),("back_close","back")):
                if int(x[d]):
                    close(100.*int(x[k])/int(x[d]),x[k+"_pct"])
                else:
                    assert not x[k+"_pct"]
    groups=read("summary")
    assert len({tuple(r[k] for k in ("field","condition","arm","level")) for r in groups})==len(groups)==270
    for q in groups:
        f=q["field"]
        rows=[r for r in cases if q["condition"]==r["condition"] and q["arm"]==r["arm"]
              and (int(r["width_mm"])==0 if f=="control" else
                   int(r["width_mm"])>0 and (f=="all" or r[f]==q["level"]))]
        assert len(rows)==int(q["scenes"])
        assert int(q["changed"])==sum(int(r["edited"])>0 for r in rows)
        for k in ("rows","resolvable","three","gained","harmed","net"):
            assert int(q[k])==sum(int(r[k]) for r in rows)
        for count in [k for k in q if k.endswith("_n")]:
            k=count[:-2]
            arr=[float(r[k]) for r in rows if r[k]!=""]
            assert int(q[count])==len(arr)
            if arr:
                close(mean(arr),q[k])
            else:
                assert q[k]==""
    out={}
    for cond in LEVELS:
        subset=[r["scene"] for r in registry if int(r["width_mm"]) and r["condition"]==cond]
        control=[r["scene"] for r in registry if not int(r["width_mm"]) and r["condition"]==cond]
        out[cond]=dict(targets=len(subset),controls=len(control),
               activations=sum(int(idx[s,"physical"]["edited"])>0 for s in subset),
               false_edits=sum(int(idx[s,"physical"]["edited"])>0 for s in control))
        assert len(subset)==80 and len(control)==4
        for arm in METHODS[:-1]:
            row={}
            for k in ("three_pct","ok10_pct","fore_ok_pct","back_close_pct","miss_pct","psnr","lpips"):
                deltas=[float(idx[s,"physical"][k])-float(idx[s,arm][k]) for s in subset]
                positive=[-v if k in ("back_close_pct","miss_pct","lpips") else v for v in deltas]
                row[k]=dict(delta=mean(deltas),better=sum(v>0 for v in positive),
                            worse=sum(v<0 for v in positive),tie=positive.count(0))
            out[cond][arm]=row
    return dict(maps=len(cases),rendered=sum(int(x["views"]) for x in cases if x["arm"]==x["source"]),
                logical=sum(int(x["views"]) for x in cases),verified_summaries=len(groups),physical_vs=out)


if __name__=="__main__":
    assert __debug__
    print(json.dumps(inspect(),allow_nan=False,indent=2))
