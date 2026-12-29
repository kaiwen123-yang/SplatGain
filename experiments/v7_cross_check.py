"""Separate choice of ray from an actual change of its supporting measurements."""
import argparse
import os
from pathlib import Path
from experiments.v7_neighbor_check import PUBLIC,read,verify_group,BANKS,SCENES,MODES,COR


def check(d,root):
    rows=read(d/"neighbor_cross.csv")
    q={(r["scene"],r["mode"],r["bank"],r["selection"]):r for r in rows}
    parent={(r["scene"],r["mode"],r["bank"]):r for r in read(d/"all_neighbors.csv")}
    keys=("samples","any","pairs","near","far")
    assert len(rows)==len(q)==40
    if root:
        verify_group(root,"neighbor_cross",10)
        assert rows==[r for m in MODES for s in SCENES for r in read(d/f"neighbor_cross_{m}_{s}.csv")]
    for s in SCENES:
        for m in MODES:
            for bank in BANKS:
                for loc in BANKS:
                    v=q[s,m,bank,loc]
                    n,a,b,c,e=[int(v[k])for k in keys]
                    assert 110592==n>=a>=b>=c>=e>=0
                    assert 0<=int(v["both_sides_in_time"])<=c
                    if bank==loc:
                        assert all(v[k]==parent[s,m,bank][k]for k in keys)
    for m in MODES:
        for loc in BANKS:
            for b in BANKS:
                print(m,loc,b,*[sum(int(q[s,m,b,loc][k])for s in COR)for k in (*keys,"both_sides_in_time")])


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--live",action="store_true")
    opt=p.parse_args()
    root=Path(os.environ["SG_RUN"])if opt.live else None
    check(root/"results"if root else PUBLIC,root)
