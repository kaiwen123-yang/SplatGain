"""Recount causal conflicts without treating the original map as surveyed truth."""
import os
from pathlib import Path
import argparse
from experiments.v7_results import PUBLIC,read,verify_group
from experiments.v7_owner_check import INNER,MODES


def check(d,root):
    table=read(d/"interventions.csv")
    allowed={(r["scene"],r["variant"]):r for r in read(d/"windows_train.csv")}
    assert len(table)==len(allowed)==72 and set(allowed)=={(r["scene"],r["variant"])for r in table}
    if root:
        import torch
        from experiments.v7_factorial import labels,old
        verify_group(root,"interventions",6)
        torch.set_num_threads(1)
    for line in table:
        s,v=line["scene"],line["variant"]
        origin=allowed[s,v]
        assert line["source"]==origin["observed"]and line["field"]==origin["source"]
        assert line["retained"]==origin["points"]
        n=int(line["tokens"])
        assert n==40*256*18==int(line["ambiguous"])+sum(int(line[f"role{i}"])for i in range(4))
        assert 0<=int(line["conflict"])<=int(line["both"])<=n-int(line["role0"])-int(line["ambiguous"])
        assert float(line["alpha_max"])<=.001 and float(line["depth_max"])<=.01
        assert float(line["delta_max"])<3.e-6
        if v!="mixed":
            assert line["role2"]==line["role3"]==line["interactive"]==line["moved"]=="0"
        if v=="real":
            assert int(line["role0"])==n
        if root:
            p=labels(s,v)
            target=p["restore"]
            assert target.shape==(40,18,256)
            assert p["cost"].shape==(*target.shape,8)
            assert (p["cost"][...,7]==0).all()
            assert (p["effect"].float().sum(-1)-p["cost"][...,0].float()).abs().amax()<.006
            for i in range(4):
                assert (target==i).sum()==int(line[f"role{i}"])
            _,original=old.files(s,v,True)
            keep=(target>0)&(original["cause"]>0)
            assert int(keep.sum())==int(line["both"])
            assert int((keep&(target!=original["cause"])).sum())==int(line["conflict"])
    for split in ("train","inner"):
        for v in MODES:
            data=[r for r in table if r["variant"]==v and (r["scene"]in INNER)==(split=="inner")]
            assert len(data)==(4 if split=="inner"else 20)
            cols=("tokens","role0","role1","role2","role3","ambiguous","interactive","negative","both","conflict")
            print(split,v,*[sum(int(t[k])for t in data)for k in cols])


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--live",action="store_true")
    options=p.parse_args()
    root=Path(os.environ["SG_RUN"])if options.live else None
    check(root/"results" if root else PUBLIC,root)
