"""Audit all nine clocks from the public process records and actual measured components."""
from pathlib import Path
from statistics import mean
import csv
import json
import sys
from unittest.mock import patch
from experiments import v3ag_audit as bench

ORDER=("go","au4","compact","plain4","ah4","pool4","short4","mute4","au3")
LEARNED=tuple(k for k in ORDER if k not in ("go","compact"))
COSTS=("load_s","init_s","base_s","proposal_s","factor_s","schur_s","inference_s","move_s","optical_s","save_s")


def audit(folder,mode):
    def table(name):
        with (folder/f"{mode}_{name}.csv").open(encoding="utf8") as f:
            return list(csv.DictReader(f))
    with patch.multiple(bench,ROOT=folder,ARMS=ORDER):
        result=bench.check(mode)
    data=table("scores")
    entries=table("details")
    cases={(q["arm"],q["scene"],q["rep"]):q for q in entries}
    assert len(entries)==len(cases)==84 and len({q["mapper"] for q in data if q["arm"] in LEARNED})==1
    for v in data:
        arm=v["arm"]
        if arm not in LEARNED:
            continue
        key=(arm,v["scene"],v["rep"])
        q=cases[key]
        assert all(q[k]==v[k] for k in ("mode","camera","sensor","map_id","writes","points","output_bytes"))
        assert q["model"]==v["params"] and q["seed"]=="11"
        assert q["kind"]=={"pool4":"2","plain4":"1"}.get(arm,"0")
        assert int(q["output_bytes"])==72+16*int(q["points"]) and int(q["pose_bytes"])==64*int(q["writes"])
        assert q["profile"]==("short" if arm=="short4" else "full") and q["nomination"]=="reference"
        assert q["policy"]==("mute" if arm=="mute4" else "learned")
        assert int(q["parameters"])==(42624786 if arm=="ah4" else 42653202)
        assert int(q["stride"])==(3 if arm=="au3" else 4)
        assert int(q["ray_hits"])>0 if arm!="ah4" else int(q["ray_hits"])==0
        assert float(q["ray_s"])<=float(q["inference_s"])
        assert int(q["points"])>=int(q["old"])+int(q["born"])>=int(q["old"])+int(q["active"])
        assert all(float(q[k])>=0. for k in COSTS)
        assert float(v["map_s"])>=float(q["prepared_s"])
        q["track_s"],q["total_s"]=float(v["track_s"]),float(v["process_s"])
        q["other_s"]=q["total_s"]-q["track_s"]-sum(float(q[k]) for k in COSTS)
        assert q["other_s"]>=-1.e-6
    stats={}
    for arm in LEARNED:
        rows=[]
        for s in bench.SCENES:
            a=[cases[arm,s,str(i)] for i in range(3)]
            selected=sorted(a,key=lambda v:v["total_s"])[1]
            rows.append(selected)
        summary={k:sum(float(r[k]) for r in rows) for k in (*COSTS,"track_s","total_s","other_s","ray_s")}
        summary["average_admitted"]=mean(sum(int(cases[arm,s,str(rep)]["born"]) for s in bench.SCENES)
                                         for rep in range(3))
        summary["max_peak_mib"]=max(float(r["peak_mib"]) for r in data if r["arm"]==arm)
        summary["mean_pose_bytes"]=mean(int(r["pose_bytes"]) for r in rows)
        stats[arm]=summary
    diversity=[]
    for scene in bench.SCENES:
        values=[r for r in entries if r["scene"]==scene and r["arm"]!="au3"]
        diversity.append(dict(scene=scene,fields=len(values),point_counts=len({r["points"] for r in values}),
                 candidate_ids=len({r["source"] for r in values}),owner_lists=len({r["owner"] for r in values})))
    return dict(**result,components=stats,candidates=diversity)


if __name__=="__main__":
    assert __debug__
    folder = Path(sys.argv[1]) if len(sys.argv)>1 else Path(__file__).resolve().parents[1]/"results/v3aw/paired"
    print(json.dumps({m:audit(folder,m) for m in ("fixed","raw")},indent=2,allow_nan=False))
