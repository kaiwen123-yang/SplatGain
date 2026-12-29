"""Verify the separate optical teacher, optimizer states and the internal object split."""
import argparse
import os
import json
from pathlib import Path
from experiments.v7_results import PUBLIC,read,verify_group
from experiments.v7_owner_check import INNER
from experiments.v7_protocol import SEEDS,HELD

OPTIONS=("release","reinforce","foreground","background")
SCENARIOS=("real","mixed")
KINDS=("joint","pooled","outer","both","blind","unsupervised")


def material(d,root):
    raw=read(d/"other_view.csv")
    records={(r["scene"],r["variant"],r["kind"]):r for r in raw}
    old={(r["scene"],r["variant"]):r for r in read(d/"windows_train.csv")}
    names=set(k[0]for k in old)
    assert len(names)==24 and not names&set(HELD)and len(raw)==len(records)==192
    if root:
        from experiments.v7_future import tensors
        import torch
        torch.set_num_threads(1)
        verify_group(root,"other_view",6)
    for s in names:
        for v in SCENARIOS:
            sample=[records[s,v,k]for k in OPTIONS]
            ref=old[s,v]
            assert all(r["source"]==ref["observed"]and r["atoms"]==ref["points"]for r in sample)
            assert all(r["split"]==("validation"if s in INNER else "fit")for r in sample)
            for key in ("observed","supervision","offers","source"):
                assert len({r[key]for r in sample})==1
            assert sample[0]["observed"]!=sample[0]["supervision"]
            assert int(sample[0]["offers"])==sum(int(q["admitted"])for q in sample[2:])
            if root:
                a=tensors(s,v)
                target=tensors(s,v,True)
                assert set(a)=={"consequence","allowed"}and set(target)=={"unseen"}
                assert a["consequence"].shape==(40,18,256,4,73)
                assert target["unseen"].shape==(40,18,256,4,9)
                assert torch.isfinite(a["consequence"]).all()and torch.isfinite(target["unseen"]).all()
                assert (a["allowed"]==a["consequence"][...,-1]).all()
                assert (target["unseen"][~a["allowed"]]==0.).all()
            for i,r in enumerate(sample):
                assert 0<=int(r["improved"])+int(r["harmed"])<=int(r["overlap"])<=int(r["admitted"])<=184320
                if root:
                    assert int(a["allowed"][...,i].sum())==int(r["admitted"])
    for v in SCENARIOS:
        for k in OPTIONS:
            group=[records[s,v,k]for s in INNER]
            print(v,k,*[sum(int(q[key])for q in group) for key in ("admitted","overlap","improved","harmed")])


def training(d,root,part):
    small=part=="local"
    kinds=("local",)if small else KINDS
    group="consequence_"+part
    trials=read(d/(group+"_models.csv"))
    index={(t["kind"],int(t["seed"])):t for t in trials}
    val=read(d/(group+"_validation.csv"))
    assert len(index)==len(trials)==len(kinds)*3==len({r["weights"]for r in trials})
    assert len(val)==24*len(trials)
    if root:
        from experiments.v7_consequence import verify
        verify_group(root,group,len(trials))
    for j in SEEDS:
        for column in ("start","schedule","prior"):
            assert len({index[k,j][column]for k in kinds})==1
        for k in kinds:
            rec=index[k,j]
            assert int(rec["steps"])==4800
            if not small:
                assert int(rec["parameters"])==44208537
            else:
                assert int(rec["parameters"])<400000
            table=[v for v in val if int(v["seed"])==j and v["kind"]==k]
            assert len(table)==24 and {(r["scene"],r["variant"],int(r["step"]))for r in table}=={
                           (s,m,t)for s in INNER for m in SCENARIOS for t in (1600,3200,4800)}
            assert all(min(float(t[name])for name in ("forecast","ordering","overlap"))>=0 for t in table)
            if root:
                header,items=verify(k,j)
                assert {h:str(x)for h,x in header.items()}==rec
                assert [{h:str(x)for h,x in a.items()}for a in items]==table
    print(part,len(trials),len(val),len(trials)*4800)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--part",choices=("material","fit","local"),default="material")
    parser.add_argument("--live",action="store_true")
    args=parser.parse_args()
    root=Path(os.environ["SG_RUN"])if args.live else None
    d=root/"results"if root else PUBLIC
    if args.part=="material":
        material(d,root)
    else:
        training(d,root,args.part)
