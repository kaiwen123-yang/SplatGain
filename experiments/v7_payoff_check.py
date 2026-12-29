"""Reconcile vote normalization, disjoint budgets and post-serialization metrics for the J study."""
from pathlib import Path
import argparse
import json
import os
from experiments.v7_results import PUBLIC,read,sha,verify_group
from experiments.v7_inner_check import validate_scores,summary
from experiments.v7_protocol import PLACE,SEEDS
from experiments.v7_future_check import KINDS

ACTORS=(*KINDS,"local")
MODES=("fixed","positive","moving","stable")
CHECKS=("no_feedback","no_evidence","shuffle_evidence","uniform","rank_roll","soft","strict",
        "only_old","only_new","release","reinforce","no_pose","no_move","no_tint")
ARMS=("protected","candidate","tint",*(f"{b}_{a}"for b in ("pool","worst","best")for a in ("fixed","positive")),
      *(f"{k}_{a}"for k in ACTORS for a in MODES),*CHECKS)


def verify(d,root,j):
    scores=read(d/f"payoff_{j}_scores.csv")
    validate_scores(scores,PLACE,ARMS)
    rows=read(d/f"payoff_{j}_maps.csv")
    meta={(t["scene"],t["arm"]):t for t in rows}
    ref={t["scene"]:t for t in read(d/"object_train_features.csv")}
    assert len(rows)==len(meta)==len(scores)==204
    weights={}
    if root:
        from experiments.v7_consequence import verify
        verify_group(root,"payoff_"+str(j),8)
        weights={k:verify(k,j)[0]["weights"]for k in ACTORS}
    else:
        for name in ("fit","local"):
            p=d/f"consequence_{name}_models.csv"
            if p.exists():
                weights.update({r["kind"]:r["weights"]for r in read(p)if int(r["seed"])==j})
    for s in PLACE:
        for a in ("protected","candidate"):
            assert meta[s,a]["field"]==ref[s][a+"_sha"]
        if root:
            folder=root/f"object_study/payoff/{j}"/s
            actual=json.loads((folder/"sealed.json").read_text())
            assert tuple(r["arm"]for r in actual)==ARMS
        n=int(ref[s]["candidate"])
        def totals(x):
            return tuple(int(x[k])for k in ("old","front","back"))
        budget=totals(meta[s,"pool_fixed"])
        for a in ARMS:
            item=meta[s,a]
            k=a.split("_")[0]if a not in CHECKS else "joint"
            assert int(item["seed"])==j and item["source"]==ref[s]["field_sha"]
            if k not in ACTORS:
                assert item["model"]=="none"
            elif k in weights:
                assert item["model"]==weights[k]
            if root:
                assert item["field"]==sha(folder/(a+".sgx"))
            if a=="protected":
                continue
            old,front,back=totals(item)
            assert int(item["points"])==n+front+back and int(item["release"])<=old
            assert all(0<=x<=b for x,b in zip(totals(item),budget))
            if a.endswith("_fixed")or a=="rank_roll":
                assert totals(item)==budget
            if a.endswith(("_moving","_stable")):
                assert totals(item)==totals(meta[s,k+"_positive"])
        assert meta[s,"only_new"]["old"]=="0"and meta[s,"only_old"]["front"]==meta[s,"only_old"]["back"]=="0"
    summary(scores,ARMS)


if __name__=="__main__":
    cli=argparse.ArgumentParser()
    cli.add_argument("seed",choices=SEEDS,type=int)
    cli.add_argument("--live",action="store_true")
    a=cli.parse_args()
    root=Path(os.environ["SG_RUN"])if a.live else None
    verify(root/"results"if root else PUBLIC,root,a.seed)
