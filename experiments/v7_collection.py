"""Non-overlapping object group and recording locations for the visibility study.

The sender can stream to a receiver. No user-specific directories or addresses
are embedded. On the server only the training group has co-located supervision.
"""
import base64
import concurrent.futures as cf
import csv
import io
import json
import os
from pathlib import Path
import re
import sys
import urllib.parse
import numpy as np
from experiments.v7_acquire import get,sha,META,FIELDS,REV,REMOTE,TREE,match_frames,emit


def panel(plan):
    result={}
    for room,objects in plan.items():
        for item in objects.split():
            stem=room+"1" if room=="meetingroom" else room
            key=room+"_"+item
            result[key]=room+"/"+item+"_"+stem
    return result


TRAIN=panel(dict(cubicle="cicada frame markerholder goat motorcycle electricbike",
                 kitchen="helicopter mantis pig lion forklift kitchensign",
                 office="rooster ship shanghaitower skyscraper snake flamingo",
                 outdoor="monkey smallexcavator mouse dragon forklift kitchensign"))
HELD=panel(dict(hallway="bluecable pottedplant trex",meetingroom="wires robot butterfly",
                lobby="rabbit pterodactyl horse",stairs="wasp woodenstand loadertruck"))
ALL={**TRAIN,**HELD}
assert len(TRAIN)==24 and len(HELD)==12
assert all(not {s.split("_")[column]for s in TRAIN}&{s.split("_")[column]for s in HELD} for column in (0,1))
# This entry exists at REV but lacks the required data/intrinsics.npy. Do not borrow K.
MISSING={"lobby_pterodactyl":"intrinsics_not_present"}
AVAILABLE=tuple(k for k in HELD if k not in MISSING)


def channels(s,i):
    if i%4==3:
        return ("rgb","reference","mask")
    return ("rgb","depth","reference","mask") if s in TRAIN else ("rgb","depth")


def index(s):
    folder=ALL[s]
    prefix=REMOTE+folder+"/"
    urls={f:prefix+f for f in META}
    urls.update({k:TREE+folder+"/data/"+v+"?limit=500"for k,v in FIELDS.items()})
    with cf.ThreadPoolExecutor(4)as pool:
        raw=dict(zip(urls,pool.map(get,urls.values()),strict=True))
    times=[r["wallclock_iso"]for r in csv.DictReader(io.StringIO(raw["frames.csv"].decode()))]
    poses=np.loadtxt(io.BytesIO(raw["CameraTrajectory.txt"]),ndmin=2)
    K=np.load(io.BytesIO(raw["data/intrinsics.npy"]),allow_pickle=False)
    assert K.shape==(3,3)and np.isfinite(K).all()
    assets={}
    for k in FIELDS:
        for r in json.loads(raw[k]):
            if r["path"].startswith(folder+"/")and r["path"].endswith(".png"):
                key=r["path"][len(folder)+1:]
                assets[key]=r["size"],r["lfs"]["oid"]
    # The first time-complete contiguous 24-pose window in the first 200 poses.
    for offset in range(min(len(poses),200)-23):
        try:
            group=list(match_frames(times,poses[offset:offset+24]))
        except ValueError:
            continue
        if len({t for j,t,T in group})!=24:
            continue
        frames=[]
        planned={}
        for i,(row,t,T)in enumerate(group):
            record=dict(index=i,position=offset+i,role="query"if i%4==3 else "map",
                        pose=T.tolist(),time=float(poses[offset+i,0]))
            for k in channels(s,i):
                key=f"data/{FIELDS[k]}/{t}.png"
                if key not in assets:
                    break
                target=f"{s}/{i:03d}_{k}.png"
                planned[target]=key,*assets[key]
                record[k]=target
            else:
                frames.append(record)
                continue
            break
        if len(frames)==24:
            meta=dict(scene=s,split="train"if s in TRAIN else "held",folder=folder,revision=REV,
                offset=offset,K=K.tolist(),meta={k:sha(raw[k])for k in META},frames=frames,
                hashes={k:r[2]for k,r in planned.items()})
            return prefix,planned,meta
    raise ValueError("no complete window in fixed search stratum: "+s)


def send(s):
    prefix,plan,meta=index(s)
    def one(key):
        name,size,digest=plan[key]
        data=get(prefix+urllib.parse.quote(name))
        assert len(data)==size and sha(data)==digest and data.startswith(b"\x89PNG\r\n\x1a\n")
        return data
    with cf.ThreadPoolExecutor(6)as pool:
        for k,v in zip(plan,pool.map(one,plan),strict=True):
            emit(k,v)
    emit(s+"/manifest.json",json.dumps(meta,ensure_ascii=True,sort_keys=True,separators=(",",":")).encode())


def validate(s,rec):
    assert s in ALL and rec["revision"]==REV and rec["folder"]==ALL[s]and rec["scene"]==s
    assert rec["split"]==("train"if s in TRAIN else "held")and len(rec["frames"])==24
    names=set()
    for i,r in enumerate(rec["frames"]):
        assert r["index"]==i and r["position"]==rec["offset"]+i
        assert r["role"]==("query"if i%4==3 else "map")
        assert set(r)&set(FIELDS)==set(channels(s,i))
        for k in channels(s,i):
            name=f"{s}/{i:03d}_{k}.png"
            assert r[k]==name
            names.add(name)
    assert names==set(rec["hashes"]) and len(names)==(90 if s in TRAIN else 54)


def accept(s):
    os.umask(0o077)
    root=Path(os.environ["SG_RUN"])/"collection"
    (root/s).mkdir(exist_ok=True,parents=True)
    seen={}
    final=None
    for line in sys.stdin.buffer:
        name,digest,code=json.loads(line)
        assert re.fullmatch(s+r"/(manifest\.json|[0-9]{3}_(rgb|depth|mask|reference)\.png)",name)
        assert name not in seen and final is None
        data=base64.b64decode(code,validate=True)
        assert sha(data)==digest and 0<len(data)<=4_000_000
        if name.endswith("json"):
            rec=json.loads(data)
            validate(s,rec)
            assert seen==rec["hashes"]
            final=digest
        f=root/name
        if f.exists():
            assert sha(f.read_bytes())==digest
        else:
            f.with_suffix(".part").write_bytes(data)
            f.with_suffix(".part").replace(f)
        seen[name]=digest
    assert final is not None
    print(s,len(seen)-1,rec["offset"],final)


def verify(s):
    root=Path(os.environ["SG_RUN"])/"collection"
    f=root/s/"manifest.json"
    rec=json.loads(f.read_bytes())
    validate(s,rec)
    for name,code in rec["hashes"].items():
        assert sha((root/name).read_bytes())==code
    return dict(scene=s,split=rec["split"],offset=rec["offset"],count=len(rec["hashes"]),
        size=sum((root/k).stat().st_size for k in rec["hashes"]),manifest=sha(f.read_bytes()))


if __name__=="__main__":
    if sys.argv[1:]==["check"]:
        from experiments.v4_controls import save
        save("collection",[verify(s)for s in (*TRAIN,*AVAILABLE)])
        save("collection_missing",[dict(scene=s,reason=v,revision=REV) for s,v in MISSING.items()])
    else:
        request,s=sys.argv[1:]
        assert s in ALL
        if request=="index":
            _,p,m=index(s)
            validate(s,m)
            print(s,m["offset"],len(p),sum(q[1]for q in p.values()))
        elif request=="verify":
            print(verify(s))
        else:
            {"receive":accept,"send":send}[request](s)
