"""Verify the recovered-clock controls with standard-library arithmetic. No feature or pose arrays needed."""
from pathlib import Path
import csv
import json
from hashlib import sha256
from statistics import mean
import sys

KEYS=("ok2_pct","ok10_pct","edge10_pct","close_pct","miss_pct","mae_cm","r3_ok10_pct",
      "r3_side_false_pct","r3_three_shape_pct","r7_three_shape_pct","psnr","ssim","lpips","bytes")
CONTROLS=("ah4","plain4","pool4","mute4","au3","native4once","shared_color","go")
LEARNED=("au4",*CONTROLS[:5])


def rows(p):
    with p.open(encoding="utf8") as f:
        return list(csv.DictReader(f))


def signatures(base):
    root=base/"results/v3av/paired"
    events=[]
    for r in rows(root/"models.csv"):
        if r["arm"] not in LEARNED:
            continue
        d=base/"anchoring/equal/sensor/maps"/r["scene"]/r["arm"]
        result=json.loads((d/"program.json").read_text())
        for a,b in (("map_id","model"),("weights","weights"),("owner","owner"),("pose_sha","pose"),
                    ("camera","camera"),("sensor","sensor"),("writes","writes"),("points","points")):
            assert str(result[a])==r[b]
        assert sha256((d/"field.sg16").read_bytes()).hexdigest()==r["model"]
        assert sha256((d/"return/poses.f32").read_bytes()).hexdigest()==r["pose"]
        k=("source","owner","action","pose_sha","weights","seed","messages","low_margin","stride",
           "active","born","old","changed","points","ray_hits","shift_mm","profile","nomination")
        events.append(dict(scene=r["scene"],arm=r["arm"],**{q:result[q] for q in k}))
    assert len(events)==36
    with (root/"signatures.csv").open("w",newline="") as out:
        writer=csv.DictWriter(out,list(events[0]),lineterminator="\n")
        writer.writeheader()
        writer.writerows(events)


def audit(root):
    logs,models,scores,summary,proof=[rows(root/(p+".csv")) for p in
                                     ("external","models","scores","summary","signatures")]
    assert len(logs)==6 and len(models)==len(scores)==54 and len(summary)==9
    assert sum(int(r["integrated"]) for r in logs)==449
    assert all(r["keyframes"]==r["writes"]==r["integrated"] and r["accepted"]=="1" and
               r["clock_exact"]=="1" and r["dropped"]=="0" and r["variant"]=="primary" for r in logs)
    ix={(r["scene"],r["arm"]):r for r in scores}
    assert len(ix)==54
    for q in models:
        assert all(ix[q["scene"],q["arm"]][k]==v for k,v in q.items())
    scenes=[q["scene"] for q in logs]
    check=[]
    for s in scenes:
        group=[r for r in scores if r["scene"]==s]
        for k in ("writes","camera","track","sensor","valid","views","queries","r3_count","r7_count"):
            assert len({r[k] for r in group})==1
        g=[q for q in proof if q["scene"]==s and q["arm"]!="au3"]
        assert len(g)==5 and all(q["seed"]=="11" and q["nomination"]=="reference" for q in g)
        assert all(q["owner"]==ix[s,q["arm"]]["owner"] and q["weights"]==ix[s,q["arm"]]["weights"] for q in g)
        check.append(dict(scene=s,sources=len({q["source"] for q in g}),owners=len({q["owner"] for q in g}),
                          points=len({q["points"] for q in g}),actions=len({q["action"] for q in g})))
    for q in summary:
        values=[ix[s,q["arm"]] for s in scenes]
        assert sum(int(r["views"]) for r in values)==401
        assert sum(int(r["valid"]) for r in values)==68713902
        for key in KEYS:
            group=[float(r[key]) for r in values if r[key]]
            assert len(group)==int(q[key+"_n"]) and abs(float(q[key])-mean(group))<1.e-8
    differences={}
    for arm in CONTROLS:
        current={}
        for key in KEYS:
            by_scene={s:float(ix[s,"au4"][key])-float(ix[s,arm][key]) for s in scenes if ix[s,arm][key]}
            direction=-1 if key in ("miss_pct","mae_cm","lpips","close_pct","bytes","r3_side_false_pct") else 1
            omit=[mean(x for j,x in by_scene.items() if j!=s) for s in by_scene]
            current[key]=dict(mean=mean(by_scene.values()),wins=sum(direction*x>0. for x in by_scene.values()),
                              paired=len(by_scene),low_loo=min(omit),high_loo=max(omit),by_scene=by_scene)
        differences[arm]=current
    return dict(maps=len(models),views=sum(int(q["views"]) for q in scores),
                warnings=sum(int(q["init_warnings"]) for q in logs),checks=check,delta=differences)


if __name__=="__main__":
    assert __debug__
    folder=Path(__file__).resolve().parents[1]/"results/v3av/paired"
    if len(sys.argv)>1:
        parent=Path(sys.argv[1])
        signatures(parent)
        folder=parent/"results/v3av/paired"
    print(json.dumps(audit(folder),indent=2,allow_nan=False))
