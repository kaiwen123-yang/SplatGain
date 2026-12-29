"""Disjoint camera partitions, quantitative votes and source-group totals."""
import os
import argparse
from pathlib import Path
from experiments.v7_results import PUBLIC,read,verify_group,COR
from experiments.v7_partition_check import PROBES

PARTS=("original","old","front","rear","holes","birth")


def verify(d,root):
    rows=read(d/"visits.csv")
    index={(r["mode"],r["scene"],r["part"]):r for r in rows}
    assert len(index)==len(rows)==108
    if root:
        from experiments.v7_visits import restore,split,aggregate
        verify_group(root,"observation_folds",18)
    for m in ("direct","prior"):
        for s in PROBES:
            ref=index[m,s,"original"]
            if root:
                raw,x,y,i,v=restore(s,m)
                groups=split(s,int(ref["frames"]))
                stats=aggregate(s,m,x,y,i,v.cpu(),groups)
                assert [{k:str(x)for k,x in t.items()}for t in stats]==[index[m,s,a]for a in PARTS]
            for a in PARTS:
                q=index[m,s,a]
                def f(k):
                    return int(q[k])
                assert 0<f("second")<f("frames")and q["frames"]==ref["frames"]
                assert f("hit")+f("far")+f("occluded")<=f("measured")<=f("projected")
                assert f("hit")<=f("patch") and f("agree_color")<=f("patch")
                assert f("clear")<=f("far")
                assert f("verified")<=f("both")<=f("seen_twice")<=f("points")
                assert f("opposed")<=f("one_clear")and f("both_clear")<=f("one_clear")<=f("points")
                assert f("both")+f("opposed")+f("no_support")<=f("points")
        for scenes in (COR,("1_desk","1_room"),("vista","vista_new","vista_b3","office")):
            for a in PARTS:
                group=[index[m,s,a]for s in scenes]
                def count(k):
                    return sum(int(t[k])for t in group)
                print(m,scenes[0],a,count("points"),*[round(100*count(k)/max(1,count("points")),4)for k in
                      ("both","opposed","one_clear","both_clear")],round(100*count("clear")/max(1,count("measured")),4))


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--live",action="store_true")
    a=p.parse_args()
    root=Path(os.environ["SG_RUN"])if a.live else None
    if root:
        import torch
        torch.set_num_threads(1)
    verify(root/"results" if root else PUBLIC,root)
