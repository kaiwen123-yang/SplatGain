"""Verify end-of-sequence failures, sensor identity, per-process timing and delivered maps."""
import argparse
import json
import math
import os
from pathlib import Path
from statistics import mean,median
from experiments.v7_results import PUBLIC,TUM,read,sha,verify_group

BLOCK=("go","low","protected","serial")
SINGLE=("go","single")
FACTS=("sensor","camera","writes")


def shutdown(d,root):
    old=[r for r in read(d/"resolution_external.csv")if r["valid"]=="0"]
    assert len(old)==2 and all(r["level"]=="full"and r["scene"]=="1_desk2"for r in old)
    rows=read(d/"shutdown.csv")
    assert [r["option"]for r in rows]==["repeat","no_ba","sensitive","both"]
    assert len({r["config"]for r in rows})==4
    if root:
        verify_group(root,"shutdown",4)
    for r in rows:
        for key in ("scene","mapper","params","paired","status","exact","valid","keyframes",*FACTS):
            assert r[key]==old[0][key]==old[1][key]
        assert r["valid"]=="0"and not r["field"] and r["status"]=="-6"
        assert int(r["writes"])==int(r["paired"])+int(r["drops"])==78
        assert r["drops"]==r["stale"]==r["missing_index"]=="1"
        if root:
            folder=root/"resolution/shutdown"/r["option"]
            place=folder/"runs"/r["scene"]
            assert sha(place/"stdout.log")==r["log"]
            assert sha(folder/"external"/r["scene"]/"config/okvis2.yaml")==r["config"]
            assert {k:str(v)for k,v in json.loads((place/"outcome.json").read_text()).items()}==r
    print("shutdown",len(rows),"incomplete deliveries")


def reference(d):
    b={r["scene"]:r for r in read(d/"quiet_batch.csv")if r["rep"]=="0"and r["arm"]=="protected"}
    g={r["scene"]:r for r in read(d/"quiet_maps.csv")if r["arm"]=="protected_0"}
    assert set(g)==set(b)==set(TUM)and sum(int(r["writes"])for r in b.values())==418
    return b,g


def validate(t,r,ref,query):
    assert all(t[k]==ref[k]for k in FACTS)
    assert all(r[k]==query[k]for k in ("valid","views","queries","r3_count","r7_count"))
    assert t["points"]==r["points"]and int(t["points"])>0
    assert t.get("field",t.get("map_id"))==r["field"]and t.get("bytes",t.get("size"))==r["size"]
    assert all(math.isfinite(float(r[k]))for k in ("ok2_pct","ok10_pct","mae_cm","miss_pct","lpips","psnr","ssim"))
    assert 0<=float(r["ok2_pct"])<=float(r["ok10_pct"])<=100.


def functional(d,root):
    b,g=reference(d)
    raw=read(d/"stream_maps.csv")
    maps={(r["scene"],r["arm"]):r for r in raw}
    assert len(maps)==len(raw)==8
    model,=read(d/"inference.csv")
    if root:
        from experiments.v7_stream_test import verify
        verify_group(root,"stream_test",6)
        assert raw==[r for s in TUM for r in read(d/("stream_"+s+".csv"))]
    tables=[]
    for mode,order in (("serial",TUM),("overlap",TUM[::-1])):
        rows=read(d/("stream_"+mode+".csv"))
        assert [t["scene"]for t in rows]==list(order)
        if root:
            check=verify(root/"stream_test"/mode,mode,order)
            assert rows==[{k:str(v)for k,v in r.items()}for r in check]
        for i,t in enumerate(rows):
            s=t["scene"]
            assert int(t["index"])==i and t["mode"]==mode and t["policy"]=="protected"
            assert t["model"]==model["sha256"]and t["scheduled"]==t["writes"]
            assert int(t["identical_map"])==int(t["field"]==b[s]["map_id"])
            validate(t,maps[s,mode],b[s],g[s])
            tables.append(t)
        print(mode,"writes",sum(int(t["writes"])for t in rows),
              "ok10",mean(float(maps[s,mode]["ok10_pct"])for s in TUM),
              "same fields",sum(int(t["identical_map"])for t in rows))
    for k in ("mapper","tracker"):
        assert len({r[k]for r in tables})==1
    for s in TUM:
        assert len({r["registration"]for r in tables if r["scene"]==s})==1


def schedule():
    for j in range(4):
        order=TUM[j:]+TUM[:j]
        for a in BLOCK[j:]+BLOCK[:j]:
            yield "bulk",a,j,order
    for j in range(3):
        for i in range(len(TUM)):
            for a in (SINGLE if (j+i)%2 else SINGLE[::-1]):
                yield "solo",a,j,(TUM[(j+i)%len(TUM)],)


def clock(d,root):
    b,g=reference(d)
    rec=read(d/"session_time.csv")
    table=read(d/"session_maps.csv")
    maps={(t["scene"],t["arm"]):t for t in table}
    assert len(rec)==len(maps)==len(table)==88
    if root:
        from experiments.v7_service_clock import STORE,output
        verify_group(root,"session",5)
        assert table==[r for s in TUM for r in read(d/("session_"+s+".csv"))]
    offset=0
    timings={}
    for i,(mode,arm,j,order)in enumerate(schedule()):
        u=rec[offset:offset+len(order)]
        offset+=len(order)
        assert [t["scene"]for t in u]==list(order)
        if root:
            proof=json.loads((STORE/f"{mode}_{arm}_{j}_{order[0]}.json").read_text())
            assert u==[{k:str(x)for k,x in v.items()}for v in proof]
        for key in ("process_s","cpu_s","host_bytes","peak_mib","samples","load_s","foreign","unknown"):
            assert len({t[key]for t in u})==1 and math.isfinite(float(u[0][key]))and float(u[0][key])>=0.
        for p,t in enumerate(u):
            assert (t["mode"],t["arm"],int(t["rep"]),int(t["trial"]),int(t["position"]))==(mode,arm,j,i,p)
            assert int(t["width"])==(160 if arm in ("low","go")else 640)
            assert int(t["samples"])>0 and float(t["peak_mib"])>0.
            assert 0.<float(t["map_s"])<=float(t["ready_s"])<float(t["process_s"])
            assert 0.<float(t["track_s"])<=float(t["ready_s"])
            if p:
                assert float(u[p-1]["ready_s"])<float(t["ready_s"])
            s=t["scene"]
            validate(t,maps[s,f"{mode}_{arm}_{j}"],b[s],g[s])
            if root:
                assert sha(output(mode,arm,j,s,p))==t["map_id"]
        timings[mode,arm,j,order[0]]=u[0]
    assert offset==88 and len(timings)==40
    for mode,arms in (("bulk",BLOCK),("solo",SINGLE)):
        for a in arms:
            entries=[r for key,r in timings.items()if key[:2]==(mode,a)]
            compared=[(r,timings[mode,"go",int(r["rep"]),r["scene"]])for r in entries]
            ratio=[float(z["process_s"])/float(t["process_s"])for t,z in compared]
            quiet=[v for v,pair in zip(ratio,compared,strict=True)
                   if all(q["foreign"]==q["unknown"]=="0"for q in pair)]
            print(mode,a,"seconds",round(median(float(r["process_s"])for r in entries),4),
                  "paired speed",round(median(ratio),4),"uncontested",len(quiet),
                  round(median(quiet),4)if quiet else "NA","max MiB",max(float(t["peak_mib"])for t in entries))


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--part",choices=("functional","clock","shutdown"),default="functional")
    p.add_argument("--live",action="store_true")
    arg=p.parse_args()
    root=Path(os.environ["SG_RUN"])if arg.live else None
    dict(functional=functional,clock=clock,shutdown=shutdown)[arg.part](root/"results"if root else PUBLIC,root)
