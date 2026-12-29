"""Check J transfer receipts, disjoint development subsets and equal-budget endpoint controls."""
import argparse
from pathlib import Path
import os
import json
from experiments.v7_results import PUBLIC,read,verify_group,sha,subset,COR
from experiments.v7_partition_check import PROBES
from experiments.v7_compare import SCENES,assay
from experiments.v7_payoff_check import ACTORS,MODES

PRE=("protected","candidate","pooled_evidence","both_halves","analytic_stable","colour")
EXTRA=("strict","soft","no_move","no_pose","no_tint","only_old","only_new","rank_roll")


def source(d,root):
    rows=read(d/"transfer_actions.csv")
    original={(v["scene"],v["mode"]):v for v in read(d/"route.csv")}
    assert len({(t["scene"],t["mode"])for t in rows})==len(rows)==12
    if root:
        verify_group(root,"transfer_actions",18)
        assert rows==[{k:str(z)for k,z in json.loads((root/"transfer_actions"/m/s/"seal.json").read_text()).items()}
                    for m in ("direct","prior")for s in PROBES if s not in COR]
    for t in rows:
        assert t["scene"]in PROBES and t["scene"]not in COR
        q=original[t["scene"],t["mode"]]
        assert t["source"]==q["packet"]and t["views"]==q["writes"]
        assert t["candidate"]==q["points"] and 0<int(t["new"])<=int(t["tokens"])*2
        assert int(t["tokens"])==int(t["views"])*int(q["windows"])*256
    print("packets",len(rows),sum(int(t["new"])for t in rows))


def verify(d,root,j):
    stage="earned_"+str(j)
    active=ACTORS if j==11 else ("joint","pooled","outer","local")
    choices=(*PRE,*(k+"_"+mode for k in active for mode in MODES),*(EXTRA if j==11 else ()))
    subset(d,root,stage,PROBES,("direct","prior"),len(choices))
    assay(d,stage,root)
    weights={}
    if root:
        from experiments.v7_consequence import verify as record
        weights={k:record(k,j)[0]["weights"] for k in active}
    else:
        for group in ("fit","local"):
            p=d/f"consequence_{group}_models.csv"
            if p.exists():
                weights.update({t["kind"]:t["weights"]for t in read(p)if int(t["seed"])==j})
    for m in ("direct","prior"):
        previous={(t["scene"],t["arm"]):t for t in read(d/f"route_eval_{m}.csv")}
        scores={(t["scene"],t["arm"]):t for t in read(d/f"{stage}_{m}.csv")}
        meta=read(d/f"{stage}_{m}_maps.csv")
        for s in PROBES:
            for a,b in (("protected","protected"),("candidate","enriched")):
                assert all(scores[s,a][k]==previous[s,b][k]for k in ("sse","ok10","ok2","miss","close","harmed"))
            records=[v for v in meta if v["scene"]==s]
            if root:
                records=json.loads((root/stage/m/"maps"/s/"sealed.json").read_text())
            if not records:
                continue
            assert tuple(q["arm"]for q in records)==choices
            tables={t["arm"]:t for t in records}
            def counts(a):
                return tuple(int(tables[a][k])for k in ("old","front","back"))
            max_counts=counts("pooled_evidence")
            n=int(tables["candidate"]["points"])
            for v in records:
                a=v["arm"]
                if a=="protected":
                    continue
                old,near,far=counts(a)
                assert int(v["points"])==n+near+far and int(v["release"])<=old
                assert all(x<=y for x,y in zip(counts(a),max_counts,strict=True))
                if a.endswith("_fixed")or a in ("both_halves","rank_roll"):
                    assert counts(a)==max_counts
                if a in PRE:
                    assert v["model"]=="none"
                else:
                    actor="joint" if a in EXTRA else a.split("_")[0]
                    if actor in weights:
                        assert v["model"]==weights[actor]
                    if a.endswith(("_moving","_stable")):
                        assert counts(a)==counts(actor+"_positive")
        for a in choices:
            def change(key):
                return sum(int(scores[s,a][key])-int(scores[s,"compact"][key])for s in COR)
            print(m,a,*[change(key) for key in ("ok10","harmed","miss","close","new_front")],
                   *[sum(int(scores[s,a][key])for s in SCENES)for key in ("obj3_hit","obj7_hit")])


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--live",action="store_true")
    p.add_argument("--seed",type=int,choices=(11,29,47))
    o=p.parse_args()
    root=Path(os.environ["SG_RUN"])if o.live else None
    d=root/"results"if root else PUBLIC
    source(d,root)
    if o.seed:
        verify(d,root,o.seed)
