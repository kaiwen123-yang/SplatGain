"""Cross-validate the raw tracker, the reused 24 fields and seven new registration arms."""
from pathlib import Path
from statistics import mean
import json
from experiments.v3bd_audit import read,close
from experiments.v3ag_audit import QUALITY,LOWER,SCENES

ROOT=Path(__file__).resolve().parents[1]/"results"
REGIMES=("raw","ray4","ray1","ray8","direct","short","all","crisp")
ARMS=("compact","au4","plain4","mute4","pool4","go")


def verify():
    here=ROOT/"v3bn"
    numbers=read(here/"numerics.csv")
    assert len(numbers)==3 and sum(int(x["derivatives"]) for x in numbers)==2304
    assert max(float(x["gradient_error"]) for x in numbers)<1.e-4
    for k in ("point_error","gauge_error","objective_error"):
        assert max(float(q[k]) for q in numbers)<1.e-8
    def index(folder,file,keys):
        group=read(folder/(file+".csv"))
        records={tuple(q[k] for k in keys):q for q in group}
        assert len(records)==len(group)
        return records
    return verify_paths(here,index,REGIMES)


def verify_paths(here,index,REGIMES):
    first=ROOT/"v3bk"
    fields=("scene","mode","arm")
    tables={}
    for tag in ("maps","scores","pose_check","returned"):
        names=fields if tag!="returned" else fields[:2]
        table=index(here,tag,names)
        ref=index(first,tag,names)
        assert len(table)==len(ref)
        for key,r in table.items():
            if key[1]=="raw":
                assert r==ref[key]
        tables[tag]=table
    tracks=index(here,"tracks",fields[:2])
    versions=index(here,"summary",fields[1:])
    matching=index(first,"graphs",("scene",))
    assert len(tracks)==32 and len(versions)==48
    assert len({x["tracker"] for x in tracks.values()})==1
    assert len({x["binary"] for x in tables["maps"].values()})==3
    for s in SCENES:
        raw=tracks[s,"raw"]
        assert raw["registration"]==matching[(s,)]["source"]
        assert len({(tables["scores"][s,m,a]["views"],tables["scores"][s,m,a]["valid"])
                    for m in REGIMES for a in ARMS})==1
        for m in REGIMES:
            b=tracks[s,m]
            assert all(b[k]==raw[k] for k in ("pairs","sampled","located","scheduled","writes","tested",
                                         "connected","long_edges","sensor"))
            r=tables["returned"][s,m]
            assert b["camera"]==r["input_sha"] and r["rows"]==b["writes"] and r["clock_exact"]=="1"
            assert max(float(r["max_m"]),float(r["max_rad"]))<1.e-6
            assert b["track"]==tables["maps"][s,m,"au4"]["clock"]
            for a in ARMS:
                h=tables["maps"][s,m,a]
                assert all(h[k]==b[k] for k in ("camera","sensor","writes"))
                assert h["map_id"]==tables["scores"][s,m,a]["map_id"]
                if a not in ("go","compact"):
                    assert all(h[k]==tables["maps"][s,m,"au4"][k] for k in ("owner","source","points","output_bytes"))
    keys=list(next(iter(versions.values())))[2:]
    for (m,a),r in versions.items():
        for k in keys:
            close(r[k],mean(float(tables["scores"][s,m,a][k]) for s in SCENES if tables["scores"][s,m,a][k]))
    def paired(left,right):
        tests={}
        for k in keys:
            sign=-1 if k in LOWER or k=="r3_side_false_pct" else 1
            d={s:float(tables["scores"][s,*left][k])-float(tables["scores"][s,*right][k])
               for s in SCENES if tables["scores"][s,*left][k] and tables["scores"][s,*right][k]}
            tests[k]=dict(delta=mean(d.values()),scenes=sum(sign*q>0. for q in d.values()),
                worst_omit=min(mean(sign*v for s,v in d.items() if s!=o) for o in d),by_scene=d)
        return dict(mean_quality=all(tests[k]["delta"]*(-1 if k in LOWER else 1)>0. for k in QUALITY),
             stable_quality=all(tests[k]["worst_omit"]>0. for k in QUALITY),tests=tests)
    reviewed={m:{a:paired((m,"au4"),(m,a)) for a in ARMS if a!="au4"} for m in REGIMES}
    for m in REGIMES[1:]:
        for a in ("au4","compact","go"):
            reviewed[m][a+"_change"]=paired((m,a),("raw",a))
    return dict(controls=24,new_fields=168,reads=sum(int(x["views"]) for x in tables["scores"].values()
        if x["mode"]!="raw"),models=reviewed)


if __name__=="__main__":
    assert __debug__
    print(json.dumps(verify(),indent=2,allow_nan=False))
