"""Recover exact inputs, precision controls and quality for the mixed-resolution execution route."""
import json
import os
import argparse
from pathlib import Path
from statistics import mean,median
from experiments.v7_results import PUBLIC,PANEL,COR,read,sha,maps,subset,verify_group
from experiments.v7_compare import assay,SCENES
from experiments.v7_reveal_check import PROBES,seams
from experiments.v7_owner_check import KINDS

REFERENCE=("base","filled","main","force","size","stiff","dense")
FAST=("input",*("ref_"+k for k in REFERENCE),*("new_"+k for k in REFERENCE),
          "trim","lean","nobirth","aggressive","narrow","targeted","backonly","small")
ACTORS=(*KINDS,"local")
ARMS=("protected","enriched","analytic",*(a+"_11"for a in ACTORS),
      "joint_locked","pooled_locked","outer_locked","local_locked",
      "norigid","noold","nonew","noactor","roll","fixed","mute","permute","nocross",
      "care","strong","sharp","subset","untinted","origin","proposed","coverage","ten")


def packet(d,root):
    A=read(d/"route.csv")
    idx={(t["scene"],t["mode"]):t for t in A}
    assert len(A)==len(idx)==32
    if root:
        verify_group(root,"route",38)
    for m in ("direct","prior"):
        old={r["scene"]:r for r in read(d/f"products_{m}_maps.csv")if r["arm"]=="protected"}
        for s in PANEL:
            if root:
                folder=root/"route"/m/s
                actual=json.loads((folder/"seal.json").read_text())
                assert sha(folder/"packet.pt")==actual["packet"]
                if s not in COR:
                    assert {k:str(v)for k,v in actual.items()}==idx[s,m]
            if s in COR:
                continue
            t=idx[s,m]
            assert t["initial"]==old[s]["field"]and t["base"]==old[s]["points"]
            assert int(t["points"])==sum(int(t[k]) for k in ("base","front","rear","holes"))
            assert int(t["windows"])==(40 if int(t["writes"])<=36 else 8)
    print("verified",len(A),"public optical packets")
    return idx


def fast(d,root):
    if root:
        verify_group(root,"fused",6)
    subset(d,root,"fastpatch",PROBES,("direct",),len(FAST))
    assay(d,"fastpatch",root)
    old={(q["scene"],q["arm"]):q for q in read(d/"project_direct_maps.csv")}
    records=seams(d,root,"fastpatch",FAST)
    rows=read(d/"fastpatch_direct.csv")
    meta=read(d/"fastpatch_direct_maps.csv")
    timing=read(d/"fused.csv")
    small=read(d/"half.csv")
    assert len(timing)==len(small)==6*len(PROBES)
    for s in PROBES:
        subset_map={q["arm"]:q for q in meta if q["scene"]==s}
        assert tuple(subset_map)==FAST
        assert subset_map["input"]["field"]==old[s,"input"]["field"]
        for a in REFERENCE:
            assert subset_map["ref_"+a]["field"]==old[s,a]["field"]
        times=[q for q in timing if q["scene"]==s]
        memory=[q for q in small if q["scene"]==s]
        assert sorted((q["kind"],q["rep"])for q in times)==[(k,str(j))for k in ("fused","reference")for j in range(3)]
        assert sorted((q["compact"],q["rep"])for q in memory)==[(str(k),str(j))for k in range(2)for j in range(3)]
        assert all(int(q["peak"])>0 and float(q["seconds"])>0 for q in times+memory)
        assert not any(int(t[k])for t in memory for k in ("count_changed","witness_changed"))
        if root:
            assert times==read(d/("fused_"+s+".csv")) and memory==read(d/("half_"+s+".csv"))
        ratio=median(float(t["seconds"])for t in times if t["kind"]=="reference")/median(
                  float(t["seconds"])for t in times if t["kind"]=="fused")
        print(s,"kernel",round(ratio,4),max(int(t["open_changes"])for t in times),
              *[round(max(int(r["peak"])for r in memory if r["compact"]==str(i))/2**20,2)for i in (0,1)])
    for a in FAST:
        q=[r for r in rows if r["scene"]in SCENES and r["arm"]==a]
        print(a,*[sum(int(t[k])for t in q)for k in ("obj3_hit","obj7_hit")],
              *[round(mean(float(t[k])for t in q),6)for k in ("ok10_pct","ok2_pct","miss_pct","close_pct","psnr")],
              sum(int(records[s,"3",a]["pattern_damaged"])for s in SCENES))


def delivered(d,root):
    src=packet(d,root)
    maps(d,root,"route_eval",ARMS)
    assay(d,"route_eval",root)
    for m in ("direct","prior"):
        records=read(d/f"route_eval_{m}_maps.csv")
        old={(r["scene"],r["arm"]):r for r in read(d/f"products_{m}.csv")}
        for q in read(d/f"route_eval_{m}.csv"):
            if q["arm"]=="protected":
                assert all(q[k]==old[q["scene"],"protected"][k]for k in ("ok10","sse","miss","close","obj3_hit","obj7_hit"))
        for t in records:
            s=t["scene"]
            assert t["source"]==src[s,m]["packet"]
            if t["arm"]=="protected":
                assert t["field"]==src[s,m]["initial"]
            if t["arm"] in ("analytic","enriched")or t["arm"].endswith("_locked"):
                assert t["points"]==src[s,m]["points"]
            assert int(t["shrink"])<=int(t["eligible"])<=int(t["open"])


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--live",action="store_true")
    p.add_argument("--part",choices=("fast","packet","delivered"),required=True)
    arg=p.parse_args()
    root=Path(os.environ["SG_RUN"])if arg.live else None
    {"fast":fast,"packet":packet,"delivered":delivered}[arg.part](root/"results"if root else PUBLIC,root)
