"""Verify the scanner experiment using only non-reversible public measurements."""
from pathlib import Path
import json
from statistics import mean
from experiments.v3bd_audit import read, close
from experiments.v3ag_audit import QUALITY, LOWER

ROOT=Path(__file__).resolve().parents[1]/"results/v3bx"
SCENES=("bonn","vista","vista_new","vista_b3","meeting","office")
LENGTH=dict(zip(SCENES,(32,48,24,24,24,24),strict=True))
ARMS=("go","compact","au4","plain4","pool4","mute4","au3","short4","ah4")
PANEL=tuple((s,m) for s in SCENES for m in
            (("main","unit","compensated") if s=="bonn" else ("main","quarter","unit")))
PARTS=("object","background","ring","unsupported","single","multiple","common_ref","common_sensor","conflict")
ZONE=("n","ok2","ok5","ok10","miss","close","fixed","lost")
PRIMARY=("au4","compact","go","plain4","pool4","mute4")
COMPARE=("compact","go","plain4","pool4","mute4","au3","short4","ah4")


def table(name):
    rows=read(ROOT/(name+".csv"))
    idx={(r["scene"],r["mode"],r.get("arm","")):r for r in rows}
    samples=ARMS if name in ("maps","scores") else ("",)
    assert len(rows)==len(idx) and set(idx)=={(s,m,a) for s,m in PANEL for a in samples}
    return idx


def check_map_inputs():
    inputs,events,fields=map(table,("inputs","external","maps"))
    for s in SCENES:
        t=[r for (name,m,a),r in inputs.items() if name==s]
        for k in ("manifest","schedule","mapping","calibration","params","config"):
            assert len({r[k] for r in t})==1
        assert len({r["track"] for r in t})==(1 if s=="bonn" else 3)
        assert len({r["sensor"] for r in t})==(3 if s=="bonn" else 1)
    for s,m in PANEL:
        q=inputs[s,m,""]
        a=events[s,m,""]
        assert int(q["writes"])==3*LENGTH[s]//4 and int(q["queries"])==LENGTH[s]//4
        assert q["writes"]==a["writes"]==a["integrated"]==a["rows"]
        assert q["track"]==a["input_sha"] and a["clock_exact"]==a["accepted"]=="1"
        assert a["drops"]==a["exit_code"]=="0" and max(float(a[k]) for k in ("max_m","max_rad"))<1.e-6
        assert all(a[k]==q[k] for k in ("config","mapping","params"))
        for method in ARMS:
            r=fields[s,m,method]
            assert r["sensor"]==q["sensor"] and r["camera"]==q["track"] and r["writes"]==q["writes"]
            if method!="go":
                assert int(r["output_bytes"])==16*int(r["points"])+72
        for k in ("source","owner","points","output_bytes"):
            assert len({fields[s,m,name][k] for name in ("au4","plain4","pool4","mute4")})==1
        assert len({fields[s,m,name]["model"] for name in ("au4","mute4","au3","short4")})==1
    return fields


def audit():
    fields=check_map_inputs()
    rows=table("scores")
    assert sum(int(r["views"]) for r in rows.values())==1188
    for (s,m,a),r in rows.items():
        reference=rows[s,m,"compact"]
        assert r["map_id"]==fields[s,m,a]["map_id"]
        assert int(r["views"])==LENGTH[s]//4 and r["valid"]==rows[s,"main","compact"]["valid"]
        close(sum(float(r[k]) for k in ("ok10_pct","close_pct","miss_pct","distant_pct")),100.)
        for zone in PARTS:
            def get(t,k):
                return int(t[zone+"_"+k])
            n=get(r,"n")
            assert n==get(reference,"n")
            assert n>=get(r,"ok10")>=get(r,"ok5")>=get(r,"ok2")>=0
            assert get(r,"ok10")+get(r,"close")+get(r,"miss")<=n
            assert get(r,"ok10")-get(reference,"ok10")==get(r,"fixed")-get(r,"lost")
            for k in ZONE[1:]:
                value=r[zone+"_"+k+"_pct"]
                if n:
                    close(value,100*get(r,k)/n)
                else:
                    assert value==""
        if s=="bonn":
            assert int(r["object_n"])==0
        else:
            assert int(r["object_n"])+int(r["background_n"])==int(r["valid"])
            assert int(r["ring_n"])<=int(r["background_n"])
            for k in ZONE:
                assert sum(int(r[z+"_"+k]) for z in ("single","multiple","unsupported"))==int(r["object_"+k])
        for radius in (3,7):
            obj=f"object_r{radius}"
            n=int(r[obj+"_count"])
            assert n==int(rows[s,"main","compact"][obj+"_count"])
            if n:
                close(r[obj+"_pct"],100*int(r[obj+"_hits"])/n)
            else:
                assert r[obj+"_pct"]==""
        assert (r["common_ref_n"]=="0")==(s in ("meeting","office"))
        assert r["common_ref_n"]==r["common_sensor_n"]
        assert int(r["ref_only_win"])+int(r["sensor_only_win"])<=int(r["common_ref_n"])
        assert int(r["ref_only_win"])<=min(int(r["common_ref_fixed"]),int(r["common_sensor_lost"]))
        assert int(r["sensor_only_win"])<=min(int(r["common_sensor_fixed"]),int(r["common_ref_lost"]))
    macro=read(ROOT/"summary.csv")
    assert len(macro)==36
    metrics=[k for k in macro[0] if k+"_n" in macro[0]]
    assert set(QUALITY).issubset(metrics)
    for t in macro:
        label,name=t["panel"],t["arm"]
        subset=SCENES if label=="main" else SCENES[1:]
        mode=label.split("_")[0]
        group=[rows[s,mode,name] for s in subset]
        for k in metrics:
            numbers=[float(r[k]) for r in group if r[k]!=""]
            assert len(numbers)==int(t[k+"_n"])
            if numbers:
                close(t[k],mean(numbers))
            else:
                assert t[k]==""
    pair={}
    for arm in COMPARE:
        per_key={}
        for k in metrics:
            diff={}
            for s in SCENES:
                x,y=rows[s,"main","au4"][k],rows[s,"main",arm][k]
                if x and y:
                    diff[s]=float(x)-float(y)
            if not diff:
                continue
            sign=-1 if k in (*LOWER,"capped_cm","r3_side_false_pct") or k.endswith(("_miss_pct","_close_pct")) else 1
            change=mean(diff.values())
            omit=[mean(v for s,v in diff.items() if s!=drop) for drop in diff] if len(diff)>1 else []
            per_key[k]=dict(delta=change,n=len(diff),wins=sum(t*sign>0. for t in diff.values()),
                  min_omit=min(omit,default=None),max_omit=max(omit,default=None),by_scene=diff,
                  favorable=change*sign>0.)
        pair[arm]=dict(metrics=per_key,primary=sum(per_key[k]["favorable"] for k in QUALITY))
    counts={}
    for a in PRIMARY:
        group=[rows[s,"main",a] for s in SCENES]
        counts[a]={k:sum(int(r[k]) for r in group) for k in ("valid","ref_only_win","sensor_only_win","both_win",
           "both_loss","object_r3_count","object_r3_hits","object_r7_count","object_r7_hits",
           *(p+"_"+k for p in PARTS for k in ZONE))}
    return dict(fields=len(fields),writes=sum(int(q["writes"]) for q in fields.values()),
                readouts=1188,macro_cells=len(metrics)*len(macro),comparisons=pair,primary_counts=counts)


if __name__=="__main__":
    assert __debug__
    print(json.dumps(audit(),indent=2,allow_nan=False))
