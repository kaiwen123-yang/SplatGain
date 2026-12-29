"""Audit the dense colour proposals and the independent-camera sheltered birth test."""
import os
import argparse
import json
from pathlib import Path
from experiments.v7_results import PUBLIC,read,sha,verify_group
from experiments.v7_owner_check import INNER
from experiments.v7_inner_check import validate_scores,summary

OPTIONS="plain unique strict holes independent small demand absent appearance supported guarded conservative texture agreement narrow opaque shuffle".split()
ARMS=("protected","joint_main",*(prefix+"_"+tag for prefix in ("protected","joint_main") for tag in OPTIONS))


def inputs(d,root):
    records=read(d/"radiometry.csv")
    idx={(r["scene"],r["variant"]):r for r in records}
    assert len(records)==len(idx)==83
    if root:
        verify_group(root,"radiometry",4)
    for split in ("train","held"):
        manifest=read(d/("windows_"+split+".csv"))
        for source in manifest:
            s,v=source["scene"],source["variant"]
            row=idx[s,v]
            assert source["observed"]==row["source"] and source["tokens"]==row["tokens"]
            assert row["views"]=="18"
            if split=="held":
                assert source["teacher"]=="none" and v=="real"
            assert 0<=int(row["mutual"])<=int(row["tokens"])
            assert all(0<=int(row[k])<=6*int(row["tokens"])for k in ("front","previous","rear","visible"))
            if root:
                assert sha(root/"object_study"/"radiometry"/s/v/"rgb.pt")==row["appearance"]
        print(split,len(manifest))


def check(d,root,stage="shelter"):
    tags="radiance depth joint soft firm selfcheck warm texture demand uniform sparse".split()
    options=OPTIONS if stage=="shelter"else [f"{k}_{n}"for k in tags for n in (1,4,12)]
    arms=("protected","joint_main",*(prefix+"_"+k for prefix in ("protected","joint_main")for k in options))
    data=read(d/(stage+"_scores.csv"))
    validate_scores(data,INNER,arms)
    meta=read(d/(stage+"_maps.csv"))
    fields={(v["scene"],v["arm"]):v for v in meta}
    original={(v["scene"],v["arm"]):v for v in read(d/"inner_maps.csv")}
    assert len(fields)==len(meta)==len(data)
    if root:
        verify_group(root,stage,8)
        assert data==[r for s in INNER for r in read(d/(stage+"_"+s+".csv"))]
    for s in INNER:
        if root:
            folder=root/"object_study"/stage/"maps"/s
            assert [{k:str(v)for k,v in r.items()}for r in json.loads((folder/"sealed.json").read_text())]==[fields[s,a]for a in arms]
        for actor in ("protected","joint_main"):
            assert fields[s,actor]["field"]==original[s,actor]["field"]
            for name in options:
                item=fields[s,actor+"_"+name]
                assert int(item["points"])==int(fields[s,actor]["points"])+int(item["possible"])
                assert 0<=int(item["possible"])<=int(item["opening"])
        for a in arms:
            if root:
                assert sha(folder/(a+".sgx"))==fields[s,a]["field"]
    summary(data,arms)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--live",action="store_true")
    p.add_argument("--part",choices=("inputs","shelter","admission"),required=True)
    args=p.parse_args()
    root=Path(os.environ["SG_RUN"]) if args.live else None
    d=root/"results"if root else PUBLIC
    if args.part=="inputs":
        inputs(d,root)
    else:
        check(d,root,args.part)
