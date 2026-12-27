"""Re-evaluate every pose-matched arm, including the direct pre-alignment reference."""
from statistics import mean
import json
from experiments.v3bn_audit import verify_paths,read,ROOT,SCENES,ARMS

BASE=ROOT/"v3bs"
CANDIDATES=("raw","symmetric","forward","absolute","partial","reverse","four","wide")


def audit():
    checks=read(BASE/"numerics.csv")
    assert len(checks)==4 and all(r["accepted"]==r["min_support"]=="80" for r in checks)
    assert max(float(r["endpoint_error"]) for r in checks)<.12
    assert max(float(r["gradient_error"]) for r in checks)<1.e-5
    def records(folder,table,names):
        rows=read(folder/(table+".csv"))
        data={tuple(x[k] for k in names):x for x in rows}
        assert len(data)==len(rows)
        return data
    summary=verify_paths(BASE,records,CANDIDATES)
    panels=records(BASE,"tracks",("scene","mode"))
    for s in SCENES:
        assert len({panels[s,m]["matches"] for m in CANDIDATES})==1
        assert len({panels[s,m]["adjusted"] for m in ("symmetric","partial","reverse","four")})==1
        assert panels[s,"raw"]["adjusted"]=="0"
        assert all(0<int(panels[s,k]["adjusted"])<=int(panels[s,k]["matches"]) for k in CANDIDATES[1:])
    keys=("scene","mode","arm")
    previous=records(ROOT/"v3bn","scores",keys)
    measured=records(BASE,"scores",keys)
    baseline=records(ROOT/"v3bn","maps",keys)
    new=records(BASE,"maps",keys)
    direct={}
    for m in CANDIDATES[1:]:
        prior="ray4" if m=="four" else "direct"
        for a in ARMS:
            paired={}
            for key in ("ok10_pct","ok2_pct","miss_pct","close_pct","edge10_pct","psnr","ssim","lpips"):
                delta={}
                for s in SCENES:
                    i,j=(s,m,a),(s,prior,a)
                    assert all(baseline[j][t]==new[i][t] for t in ("sensor","writes","binary"))
                    assert measured[i]["valid"]==previous[j]["valid"]
                    delta[s]=float(measured[i][key])-float(previous[j][key])
                paired[key]=dict(delta=mean(delta.values()),values=delta)
            direct.setdefault(m,{})[a]=paired
    return dict(**summary,vs_same_solver=direct)


if __name__=="__main__":
    assert __debug__
    print(json.dumps(audit(),indent=2,allow_nan=False))
