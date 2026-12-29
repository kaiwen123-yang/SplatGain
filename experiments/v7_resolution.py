"""418 writes, three source resolutions, retained-frame GOFusion and matched sensor-only optical input."""
import json
import hashlib
import os
import sys
from unittest.mock import patch
import cv2
import numpy as np
import torch
from experiments import v7_external as other,v4_read
from experiments.v7_map import ROOT,run,setup,TUM,read,sha,emit,atomic
from experiments.v7_cycle import BASE
from experiments.v3ad_baseline import files
from experiments.v5_summary import verify_group
from splatgain.v7_service import unpack_stream,load_weights,map_inputs
from splatgain.v3x_compact import unpack
from splatgain.v5_wire import decode

HOME=ROOT/"resolution"
LEVEL={"low":4,"half":2,"full":1}
SHAS={
    "full":("47ac979ebaf3610bfa01522d857db795f4633e7d3a7b254dc99847abb95d2dcd",
            "746502658c4af240801fa2bc0411e574e35a04f8d42d42b5ccde0979738c34a2"),
    "half":("af76b54125cd604d4c52b71529f1ee56ecd71d0c3fa6993a9cf5e3532e462756",
            "1f99860c5ca36c60bfb5845e5e9c46fa9f3886db88806fb002ac90192e8359f2")}
VARIANTS=("sensor","links")
REPS=(0,1)


def inputs(s,level):
    d=ROOT/"quiet/0/protected"/s
    ref,=[x for x in read(ROOT/"results/quiet_batch.csv")if x["scene"]==s and x["arm"]=="protected" and x["rep"]=="0"]
    source=d/"tracker"/"mav0"
    assert sha(source/"gt_trajectory.csv")==ref["camera"]
    c,z,k,T,e=unpack_stream(source)
    assert len(T)==int(ref["writes"])
    start=LEVEL[level]
    offset=0 if start==1 else 1
    c=c[:,offset::start,offset::start]
    z=z[:,offset::start,offset::start]
    k=[k[0]/start,k[1]/start,(k[2]-offset)/start,(k[3]-offset)/start]
    return c,z,k,T,e,d,source,ref


def prepare(s):
    for level in LEVEL:
        c,z,k,T,e,d,src,ref=inputs(s,level)
        folder=HOME/level/"inputs"/s
        inlet=folder/"tracker/mav0"
        folder.mkdir(parents=True,exist_ok=True)
        entries=read(src/"rgb0/data.csv")
        assert len(entries)==len(T)
        h=hashlib.sha256()
        for tag in ("rgb0","depth0"):
            (inlet/tag/"data").mkdir(exist_ok=True,parents=True)
            out=inlet/tag/"data.csv"
            if not out.exists():
                out.write_bytes((src/tag/"data.csv").read_bytes())
        for i,item in enumerate(entries):
            name=item["filename"]
            for tag,arr in (("rgb0",c[i,:,:,::-1]),("depth0",z[i])):
                if level=="low":
                    assert np.array_equal(cv2.imread(str(src/tag/"data"/name),-1),arr)
                dest=inlet/tag/"data"/name
                if not dest.exists():
                    assert cv2.imwrite(str(dest),arr)
                assert np.array_equal(cv2.imread(str(dest),-1),arr)
            h.update(c[i].tobytes()+z[i].astype("<u2").tobytes())
        p=inlet/"gt_trajectory.csv"
        if not p.exists():
            p.write_bytes((src/"gt_trajectory.csv").read_bytes())
        table,sensor=files(inlet)
        assert h.hexdigest()==sensor and table==entries and sha(p)==ref["camera"]
        if level=="low":
            assert sensor==ref["sensor"]
        with open(d/"result.json") as f:
            result=json.load(f)
        assert result["field"]==ref["map_id"]and len(unpack((d/"seed.sg16").read_bytes()))>0
        rec=dict(scene=s,level=level,camera=sha(p),sensor=sensor,writes=len(T),width=z.shape[2],height=z.shape[1],
                 initial=sha(d/"seed.sg16"),fx=k[0],fy=k[1],cx=k[2],cy=k[3])
        atomic(folder/"seal.json",rec)
        print(s,level,len(T),k,rec["width"])


def go(s,level,j):
    target=HOME/level
    d=target/f"repeat{j}"
    def stage(raw,K,name):
        if name not in ("okvis2.yaml","se2.yaml") or level=="low":
            return raw
        source=BASE/"gopanel"/level/"external"/s/"config"/name
        assert sha(source)==SHAS[level][int(name=="se2.yaml")]
        return source.read_text()
    def sensor(scene):
        c,z,k,T,*extra=inputs(scene,level)
        return c,z,k,T,None
    with patch.multiple(other,HERE=target,OUT=d,configure=stage,source=sensor):
        other.build(s)


@torch.inference_mode()
def own(s):
    setup()
    torch.cuda.set_per_process_memory_fraction(.135)
    rec,=read(ROOT/"results/inference.csv")
    net=load_weights(ROOT/"inference"/rec["file"],rec["sha256"])
    folder=HOME/"splat"/s
    folder.mkdir(exist_ok=True,parents=True)
    records=[]
    for level in LEVEL:
        c,z,k,T,e,d,src,ref=inputs(s,level)
        meta=json.loads((HOME/level/"inputs"/s/"seal.json").read_text())
        assert meta["initial"]==sha(d/"seed.sg16")
        g=unpack((d/"seed.sg16").read_bytes())
        for tag in VARIANTS:
            evidence=e if tag=="links"else np.empty((0,19),dtype="d")
            payload=map_inputs(net,c,z,k,T,g,evidence,"protected")
            name=level+"_"+tag
            path=folder/(name+".sgx")
            path.write_bytes(payload)
            record=dict(arm=name,scene=s,sensor=meta["sensor"],camera=meta["camera"],model=rec["sha256"],
                        field=sha(path),size=len(payload),points=len(decode(payload)),links=len(evidence))
            print(s,level,tag,len(evidence),record["points"])
            records.append(record)
    atomic(folder/"sealed.json",records)


def assess(s):
    results=json.loads((HOME/"splat"/s/"sealed.json").read_text())
    paths=[(r["arm"],HOME/"splat"/s/(r["arm"]+".sgx"),r["field"])for r in results]
    for level in LEVEL:
        for j in REPS:
            d=HOME/level/f"repeat{j}"
            q=json.loads((d/"runs"/s/"receipt.json").read_text())
            if q["valid"]:
                with patch.object(other,"OUT",d):
                    paths.append((level+"_go_"+str(j),other.artifact(s),q["field"]))
    with patch.object(v4_read,"unpack",decode):
        rows=v4_read.evaluate(s,paths,HOME/"views"/s,"symmetric")
    emit.save("resolution_"+s,rows)


def queue():
    verify_group(ROOT,"quiet",5)
    tasks={s:(set(),"v7_resolution",["prepare",s],[f"resolution/{k}/inputs/{s}/seal.json"for k in LEVEL])for s in TUM}
    pending=set(tasks)
    for s in TUM:
        tasks["fit_"+s]=(pending,"v7_resolution",["own",s],[f"resolution/splat/{s}/sealed.json"])
    for level in LEVEL:
        for s in TUM:
            for j in REPS:
                tag=f"go_{j}_{level}_{s}"
                tasks[tag]=(pending,"v7_resolution",["go",s,level,str(j)],
                   [f"resolution/{level}/repeat{j}/runs/{s}/receipt.json"])
    inferred=set(tasks)
    for s in TUM:
        tasks["read_"+s]=(inferred,"v7_resolution",["assess",s],[f"results/resolution_{s}.csv"])
    run("resolution",tasks,2)
    def item(file):
        return json.loads(file.read_text())
    emit.save("resolution_inputs",[item(HOME/k/"inputs"/s/"seal.json")for s in TUM for k in LEVEL])
    emit.save("resolution_external",[dict(level=k,rep=j,**item(HOME/k/f"repeat{j}"/"runs"/s/"receipt.json"))
                       for s in TUM for k in LEVEL for j in REPS])
    emit.save("resolution_own",[r for s in TUM for r in item(HOME/"splat"/s/"sealed.json")])
    emit.save("resolution_views",[r for s in TUM for r in read(ROOT/"results"/f"resolution_{s}.csv")])


if __name__=="__main__":
    os.umask(0o077)
    cv2.setNumThreads(1)
    if sys.argv[1:]:
        op=sys.argv[1]
        {"prepare":prepare,"go":go,"own":own,"assess":assess}[op](*sys.argv[2:])
    else:
        queue()
