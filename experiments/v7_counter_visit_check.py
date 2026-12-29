"""Verify new loss and repair counts against two fixed references per camera."""
import json
import os
from pathlib import Path
import argparse
from experiments.v7_results import PUBLIC,read,COR,subset
from experiments.v7_virtual_check import table
from experiments.v7_counter_grid import ACTORS,SEEDS

SCENES=("1_room","1_desk",*COR)
WRITES=("empty","direct","flex","swapped","safe","guard","guard_roll")
ARMS=("anchor","initial","upper",*(k+"_"+x for k in ACTORS for x in WRITES))


def stage(j):
    assert j in SEEDS
    return f"counter_visit_{j}"


def check(d,j,root):
    tag=stage(j)
    subset(d,root,tag,SCENES,("direct","prior"),len(ARMS))
    model={r["kind"]:r["weights"]for r in read(d/f"countervalue_{j}_models.csv")}
    raw=read(d/f"{tag}_changes.csv")
    records={(q["scene"],q["mode"],q["arm"]):q for q in raw}
    assert len(raw)==len(records)==10*len(ARMS)
    if root:
        from experiments.v7_counter_visit import summaries
        from splatgain.v7_countercommit import audit,rearrange
        from splatgain.v7_lock import opacity
        from splatgain.v7_barrier import replace_opacity
        import numpy as np
        assert raw==[{k:str(v)for k,v in q.items()}for q in summaries(j)]
    for m in ("direct","prior"):
        scores=table(read(d/f"{tag}_{m}.csv"))
        prior=table(read(d/f"neighbors_route_11_{m}.csv"))
        for s in SCENES:
            for name in ("compact","anchor","initial","upper"):
                assert all(scores[s,name][k]==prior[s,name][k]for k in ("ok2","ok10","close","miss","sse","valid"))
            if root:
                path=root/tag/m/"maps"/s
                fields={v["arm"]:v for v in json.loads((path/"sealed.json").read_text())}
            for kind in ACTORS:
                prefix=kind+"_"
                actions={a:records[s,m,prefix+a]for a in WRITES}
                for a in WRITES:
                    v=actions[a]
                    assert int(v["selected"])==18<int(v["writes"])
                    t=scores[s,prefix+a]
                    for code,key in (("self",prefix+"empty"),("anchor","anchor")):
                        r=scores[s,key]
                        assert int(t["ok10"])-int(r["ok10"])==int(t[code+"_fix"])-int(t[code+"_harm"])
                        assert int(t["miss"])-int(r["miss"])==int(t[code+"_miss"])-int(t[code+"_fill"])
                        assert int(t["close"])-int(r["close"])==int(t[code+"_near"])-int(t[code+"_clear"])
                        assert int(t[code+"_edge"])<=int(t[code+"_harm"])
                for k in ("born","raised","lower","amount"):
                    assert actions["swapped"][k]==actions["flex"][k]
                    assert actions["guard_roll"][k]==actions["guard"][k]
                    assert int(actions["empty"][k])==0<=int(actions["guard"][k])<=int(actions["safe"][k])<=int(actions["flex"][k])
                if root:
                    rows={a:(path/(prefix+a+".sgx")).read_bytes()for a in WRITES}
                    n=fields["initial"]["points"]
                    audit(rows,n)
                    assert rearrange(rows["empty"],rows["guard"],n)==rows["guard_roll"]
                    x,y,z=(opacity(rows[q])for q in ("empty","safe","guard"))
                    assert replace_opacity(rows["empty"],z)==rows["guard"]
                    assert ((z>=np.minimum(x,y))&(z<=np.maximum(x,y))).all()
                    for a in WRITES:
                        assert fields[prefix+a]["model"]==model[kind]
        for actor in ACTORS:
            for rule in WRITES:
                name=actor+"_"+rule
                def sm(k):
                    return sum(int(scores[s,name][k])for s in COR)
                def delta(k):
                    return sm(k)-sum(int(scores[s,actor+"_empty"][k])for s in COR)
                print(m,name,*[delta(k)for k in ("ok10","ok2","miss","close")],
                      *[sm(k)for k in ("self_fix","self_harm","self_near","self_fill","self_miss","anchor_fix","anchor_harm")],
                      sum(int(records[s,m,name]["amount"])for s in COR))


if __name__=="__main__":
    cli=argparse.ArgumentParser()
    cli.add_argument("seed",type=int,choices=SEEDS)
    cli.add_argument("--live",action="store_true")
    opt=cli.parse_args()
    root=Path(os.environ["SG_RUN"])if opt.live else None
    check(root/"results"if root else PUBLIC,opt.seed,root)
