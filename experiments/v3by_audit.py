"""Rebuild identity, training schedule and all decisions from the public receipts."""
from pathlib import Path
from statistics import mean
from hashlib import sha256
from math import isfinite
import csv
import io
import json
import gzip
import sys
from experiments.v3bd_audit import read, close

ROOT=Path(__file__).resolve().parents[1]/"results/v3by"
OLD=ROOT.parent/"v3bl"
SEEDS=("11","29","47")
KINDS=("joint","camera","ray","pool","diagonal","shuffled")
CONTROL=("fixed_pose","anchor_pose","zero_pose","no_return")
EARLIER=("local","plain","external","contact_pool","optical","prior_outside")
INTERVENTIONS=("silent","shift","reverse","no_camera","no_ray")
CASES=(*KINDS,*INTERVENTIONS,*CONTROL,*EARLIER)
BASE=("base","sequential","finite","untrained")
MODES=("raw","fixed","bearing","direct","symmetric")
SCENES=("1_desk","1_desk2","1_xyz","1_room")


def index(phase):
    return {(q["kind"],q["seed"]):q for q in read(phase/"models.csv")}


def curve(folder,row):
    s=folder/"curves"/(row["kind"]+"_"+row["seed"]+".csv.gz")
    blob=gzip.decompress(s.read_bytes())
    assert sha256(blob).hexdigest()==row["curve"]
    return list(csv.DictReader(io.StringIO(blob.decode("utf8"))))


def training():
    known=index(OLD)
    prev={j:known["joint",j] for j in SEEDS}
    pilot=read(ROOT/"pilot.csv")
    rows=read(ROOT/"models.csv")
    assert len(rows)==len({r["final"] for r in rows})==18
    assert {(r["kind"],r["seed"]) for r in rows}=={(k,s) for k in KINDS for s in SEEDS}
    assert {q["code"] for q in pilot}=={q["code"] for q in rows} and len({q["code"] for q in rows})==1
    assert tuple(q["kind"] for q in pilot)==KINDS
    assert all(q["initial"]==prev["11"]["initial"] and all(isfinite(float(q[k])) and float(q[k])>0.
        for k in ("first","proposal","message","from_contrast","contrast","camera_pressure","ray_pressure")) for q in pilot)
    source=sha256((OLD/"examples.csv").read_bytes()).hexdigest()
    events=[]
    for q in rows:
        s=q["seed"]
        assert q["parameters"]=="42653202" and q["steps"]=="432" and q["inputs"]==source
        assert all(q[k]==prev[s][k] for k in ("inputs","order","steps","parameters","initial","dimension"))
        sequence=curve(ROOT,q)
        assert len(sequence)==432
        for i,(a,b) in enumerate(zip(sequence,curve(OLD,prev[s]),strict=True),1):
            assert all(a[k]==b[k] for k in ("step","epoch","scene","example","temperature","lr"))
            assert i==int(a["step"]) and all(isfinite(float(z)) for k,z in a.items() if k!="scene")
            assert float(a["feedback"])>0.
        events.append(dict(seed=s,arm=q["kind"],**{k:mean(float(r[k]) for r in sequence[-144:]) for k in
            ("loss","good10","good02","coverage","future","rgb","feedback")}))
    return dict(models=len(rows),updates=432*len(rows),examples=144,history=events)


def key(q):
    return q["mode"],q["scene"],q["method"],q["seed"]


def deliveries():
    weights=index(ROOT)
    previous=index(OLD)
    prior=index(ROOT.parent/"v3ah")
    expected={(m,s,k,n) for m in MODES for s in SCENES for k in (*BASE,*CASES)
              for n in (SEEDS if k in CASES else ("0",))}
    out=read(ROOT/"maps.csv")
    scores=read(ROOT/"scores.csv")
    assert len(out)==len(scores)==len(expected)==1340
    assert sum(int(r["views"]) for r in scores)==27135
    maps={key(q):q for q in out}
    rows={key(q):q for q in scores}
    assert set(maps)==set(rows)==expected
    for (m,s,k,n),q in maps.items():
        base=maps[m,s,"base","0"]
        t=rows[m,s,k,n]
        ref=rows[m,s,"base","0"]
        assert all(q[v]==base[v] for v in ("track","sensor","field","camera","writes","features","candidates",
            "support","error","precision","optical","incidence","indices","bytes","points","surface_solver"))
        assert q["map_id"]==t["map_id"] and q["arm"]==t["arm"] and q["applied"]==q["optical_cameras"]
        assert t["views"]==ref["views"] and t["valid"]==ref["valid"]
        assert int(t["net"])==int(t["gained"])-int(t["harmed"])
        close((float(t["ok10_pct"])-float(ref["ok10_pct"]))*int(t["valid"])/100.,t["net"])
        if k in BASE:
            assert not q["model"]
            continue
        if k=="prior_outside":
            identity=prior["joint",n]
        elif k in EARLIER:
            identity=previous[{"local":"joint","contact_pool":"pool"}.get(k,k),n]
        else:
            identity=weights[k if k in KINDS else "joint",n]
        assert q["model"]==identity["final"]
        full=maps[m,s,"joint",n]
        if k in CONTROL[:3]:
            assert q["assignment"]==full["assignment"] and int(q["changed"])==0
        if k=="no_return":
            assert q["applied"]==full["applied"]
        if k in (*KINDS,*INTERVENTIONS):
            assert (float(q["contrast"])==0.)==(k=="silent")
            assert float(q["ray_pressure"])>0. and float(q["camera_pressure"])>0.
    panels=read(ROOT/"summary.csv")
    pairs=read(ROOT/"paired.csv")
    assert len(panels)==125 and len(pairs)==120
    keys=list(panels[0])[3:]
    for v in panels:
        block=[r for r in scores if (r["mode"],r["method"])==(v["mode"],v["arm"])]
        assert len(block)==int(v["fields"]) and len(block) in (4,12)
        for k in keys:
            close(v[k],mean(float(t[k]) for t in block))
    tests={}
    for v in pairs:
        m,a=v["mode"],v["control"]
        d={}
        for s in SCENES:
            for n in SEEDS:
                x,y=rows[m,s,"joint",n],rows[m,s,a,n if a in CASES else "0"]
                d[s,n]={k:float(x[k])-float(y[k]) for k in keys}
        scenes={s:mean(d[s,n]["ok10_pct"] for n in SEEDS) for s in SCENES}
        seeds={"seed"+j:mean(d[s,j]["ok10_pct"] for s in SCENES) for j in SEEDS}
        delta={k:mean(q[k] for q in d.values()) for k in keys}
        for k,val in {**scenes,**seeds,**delta}.items():
            close(v[k],val)
        ok=(min(seeds.values())>0. and sum(z>0. for z in scenes.values())>=3 and
            delta["ok10_pct"]>0. and delta["edge10_pct"]>=0. and delta["miss_pct"]<=0.)
        assert int(v["passed"])==int(ok)
        tests.setdefault(m,{})[a]=dict(wins=sum(q["ok10_pct"]>0. for q in d.values()),
            min_seed=min(seeds.values()),min_omit=min(mean(z for s,z in scenes.items() if s!=i) for i in scenes),
            passed=ok,delta=delta)
    actions={}
    for k in (*KINDS,*INTERVENTIONS,*EARLIER):
        group=[int(q["changed"]) for q in out if q["method"]==k]
        actions[k]=dict(changed=sum(group),positive=sum(z>0 for z in group),pairs=len(group))
    return dict(maps=len(out),readouts=27135,actions=actions,comparisons=tests)


if __name__=="__main__":
    assert __debug__
    print(json.dumps({"training":training,"delivery":deliveries}[sys.argv[1]](),indent=2,allow_nan=False))
