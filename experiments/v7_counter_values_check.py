"""Verify matched internal rays, independent of whether a proposed edit was actually written."""
import argparse
import os
import math
from pathlib import Path
from experiments.v7_results import PUBLIC,read,verify_group
from experiments.v7_counter_grid import ACTORS,SEEDS
from experiments.v7_protocol import PLACE


def check(d,j,root):
    tag=f"counter_values_{j}"
    weights={r["kind"]:r["weights"]for r in read(d/f"countervalue_{j}_models.csv")}
    payload=read(d/f"{tag}.csv")
    assert len(payload)==len(ACTORS)*4*3*3
    if root:
        verify_group(root,tag,len(ACTORS))
        assert payload==[r for k in ACTORS for r in read(d/f"{tag}_{k}.csv")]
    arcs={}
    for t in payload:
        assert t["kind"]in ACTORS and t["model"]==weights[t["kind"]]and int(t["seed"])==j
        assert t["scene"]in PLACE and t["variant"]in ("real","motion","mixed")
        assert t["role"]in ("camera","old","birth")
        v={k:float(a)for k,a in t.items()if k not in ("scene","kind","variant","role","model")}
        assert all(math.isfinite(x)for x in v.values())
        assert 0<v["valid"]<=110592 and v["positive"]+v["negative"]<=v["valid"]
        assert v["correct"]<=min(v["positive"],v["predicted"])and v["wrong"]<=v["predicted"]
        assert v["stopped"]+v["predicted"]==v["valid"]
        assert v["wrong"]+v["stopped_bad"]==v["negative"]
        assert abs(v["accepted_sum"]+v["rejected_sum"]-v["target_sum"])<1.e-6
        for prefix in ("initial","proposal","route"):
            assert sum(v[prefix+"_"+k]for k in ("ok10","miss","near"))<=v["valid"]
            assert v[prefix+"_ok10"]-v["initial_ok10"]==v[prefix+"_fix"]-v[prefix+"_harm"]
        identifier=t["scene"],t["variant"]
        before=tuple(v[x]for x in ("valid","initial_ok10","initial_miss","initial_near"))
        assert arcs.setdefault(identifier,before)==before
        if t["kind"]=="passive":
            assert v["stopped"]==0
    assert len(arcs)==12
    groups={(t["scene"],t["variant"],t["kind"],t["role"])for t in payload}
    assert len(groups)==len(payload)
    for kind in ACTORS:
        for variant in ("real","motion","mixed"):
            for role in ("camera","old","birth"):
                rows=[t for t in payload if t["kind"]==kind and t["variant"]==variant and t["role"]==role]
                assert len(rows)==4
                def sm(k):
                    return sum(float(q[k])for q in rows)
                def rate(k):
                    return round(sm(k)/sm("valid"),6)
                print(j,kind,variant,role,*[rate(k)for k in ("abs_error","abs_target","abs_scrambled")],
                      *[int(sm(k))for k in ("predicted","correct","wrong","negative","proposal_harm","proposal_fix","route_harm","route_fix")])


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("seed",type=int,choices=SEEDS)
    p.add_argument("--live",action="store_true")
    opt=p.parse_args()
    root=Path(os.environ["SG_RUN"])if opt.live else None
    check(root/"results"if root else PUBLIC,opt.seed,root)
