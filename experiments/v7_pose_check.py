"""Fold-only verification of pre-query pose correction and independent changes of the map."""
import argparse
import os
from pathlib import Path
from experiments.v7_results import PUBLIC,read,verify_group,COR
from experiments.v7_compare import SCENES

SERVICES=("graph","identity","first","second","full","half","double","reverse","shift","turn",
          "earlier","witness","strict","consensus")
UPDATES=("repeat","bilateral","recent","conservative","reverse","misplaced")
SHOTS=(190,196,192)


def validate_poses(d,root):
    rows=read(d/"pose_service.csv")
    assert len(rows)==42
    if root:
        import numpy as np
        from experiments.v7_relocate import saved,load
        verify_group(root,"prior_sensor",3)
        verify_group(root,"pose_service",3)
    for i,s in enumerate(COR):
        items=[v for v in rows if int(v["fold"])==i+1]
        assert tuple(t["arm"]for t in items)==SERVICES
        stats={t["arm"]:t for t in items}
        if root:
            x=load(i+1)
            poses=saved(i+1)
            assert np.array_equal(poses["identity"],x["baseline"],equal_nan=True)
            assert np.array_equal(poses["graph"],x["graph"],equal_nan=True)
            assert all(np.array_equal(np.isfinite(t),np.isfinite(x["baseline"]))for t in poses.values())
        for t in items:
            n=int(t["views"])-int(t["lost"])
            assert n==(397,369,386)[i] and int(t["sensors"])==2*n
            assert int(t["writes"])==SHOTS[i]and 0<=int(t["active"])<=n
        assert stats["identity"]["active"]=="0"and int(stats["strict"]["active"])<=int(stats["witness"]["active"])
        assert int(stats["consensus"]["active"])<=int(stats["witness"]["active"])
    print("prior frames",sum(int(r["sensors"])for r in rows if r["arm"]=="identity"),"query dates",1158,"missing",6)


def validate_build(d,root,external):
    if external:
        rows=read(d/"corridor_external.csv")
        assert len(rows)==6 and len({(t["scene"],t["resolution"])for t in rows})==6
        if root:
            from experiments.v7_private_go import receipts
            verify_group(root,"corridor_external",6)
            assert rows==[{k:str(v)for k,v in r.items()}for r in receipts()]
        for t in rows:
            assert int(t["writes"])==SHOTS[COR.index(t["scene"])]
            if t["valid"]=="1":
                assert t["writes"]==t["paired"]==t["keyframes"]and t["exact"]=="1" and t["status"]=="0"
                assert max(float(t["max_m"]),float(t["max_rad"]))<1.e-6
            else:
                assert t["valid"]=="0" and t["keyframes"]=="0"
        print("external",len(rows),sum(int(t["valid"])for t in rows),"complete")
    else:
        rows=read(d/"write_pose.csv")
        assert len(rows)==18
        if root:
            from experiments.v7_rebuild_pose import check
            verify_group(root,"write_pose",3)
            assert rows==[{k:str(v)for k,v in q.items()}for i in (1,2,3)for q in check(i)]
        for i in range(3):
            items=[t for t in rows if int(t["fold"])==i+1]
            assert tuple(t["arm"]for t in items)==UPDATES
            assert all(int(t["writes"])==SHOTS[i] and 0<=int(t["active"])<SHOTS[i]for t in items)
            assert items[0]["active"]=="0"
        print("rebuilds",len(rows),"identical seeds",sum(int(t["same_initial"])for t in rows if t["arm"]=="repeat"))


def check(d,root,table):
    if table!="prior_score":
        validate_build(d,root,table=="pose_external")
    rows=read(d/(table+".csv"))
    if root:
        verify_group(root,table,3)
        assert rows==[q for n in (1,2,3) for q in read(d/f"{table}_{n}.csv")]
    groups={}
    agg={r["scene"]:r for r in read(d/"route_eval_direct.csv")if r["arm"]=="protected"}
    for s in COR:
        series=[t for t in rows if t["scene"]==s]
        if table=="prior_score":
            assert {r["arm"]for r in series}==set(SERVICES)
        else:
            if table=="pose_external":
                candidates=["protected",*["go_"+r["resolution"]for r in read(d/"corridor_external.csv")
                                      if r["valid"]=="1"and r["scene"]==s]]
                frames=("identity","full","witness")
            else:
                candidates=["protected",*(v+"_"+k for v in UPDATES for k in ("seed","net"))]
                frames=("identity","full")
            assert [t["arm"]for t in series]==[candidate+"_"+u for u in frames for candidate in candidates]
        assert len({r["arm"]for r in series})==len(series)
        first=series[0]
        assert all(agg[s][k]==first[k]for k in ("valid","views","lost","ok2","ok10","miss","close","distant","sse"))
        for t in series:
            assert t["valid"]==first["valid"]and t["lost"]==first["lost"]
            assert int(t["net"])==int(t["ok10"])-int(first["ok10"])==int(t["gained"])-int(t["harmed"])
            assert int(t["valid"])==sum(int(t[k])for k in ("ok10","miss","close","distant"))
            groups.setdefault(t["arm"],[]).append(t)
    for arm,series in groups.items():
        def total(k):
            return sum(int(q[k])for q in series)
        def avg(k):
            return round(sum(float(q[k])for q in series)/len(series),5)
        if len(series)==3:
            assert total("views")==1158 and total("lost")==6 and total("valid")==182225898
        print(arm,len(series),round(100*total("ok10")/total("valid"),5),
            *[total(k)for k in ("net","harmed","miss","close")],*[avg(k)for k in ("psnr","ssim","lpips")])


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--part",required=True,choices=("inputs","prior_score","write_pose","pose_rebuilt","corridor_external","pose_external"))
    p.add_argument("--live",action="store_true")
    a=p.parse_args()
    root=Path(os.environ["SG_RUN"])if a.live else None
    d=root/"results"if root else PUBLIC
    validate_poses(d,root)
    if a.part in ("write_pose","corridor_external"):
        validate_build(d,root,a.part=="corridor_external")
    elif a.part!="inputs":
        check(d,root,a.part)
