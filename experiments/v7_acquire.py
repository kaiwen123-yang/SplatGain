"""Stream only the three pinned, newly declared VisTa3D slices. No local sensor copy."""
import concurrent.futures as cf
import base64
import csv
import hashlib
import io
import json
import os
from pathlib import Path
import re
import sys
import time
import urllib.parse
import urllib.request
from urllib.error import HTTPError,URLError
import numpy as np
from splatgain.real.vista import REV,match_frames,FIELDS,META

SCENES={"bike":"stairs/bike_stairs","wing":"outdoor/dragonfly_outdoor","fan":"lobby/portablefan_lobby"}
REMOTE="https://huggingface.co/datasets/shaniaguo/VisTa3D/resolve/"+REV+"/"
TREE="https://huggingface.co/api/datasets/shaniaguo/VisTa3D/tree/"+REV+"/"
COUNT=24


def get(url):
    for trial in range(5):
        try:
            with urllib.request.urlopen(url,timeout=35) as stream:
                result=stream.read(4_000_001)
            if not 0<len(result)<=4_000_000:
                raise ValueError("unexpected source size")
            return result
        except (OSError,HTTPError,URLError) as e:
            if getattr(e,"code",None) in (401,403,404) or trial==4:
                raise
            time.sleep(2**trial)


def sha(data):
    return hashlib.sha256(data).hexdigest()


def request(scene):
    folder=SCENES[scene]
    prefix=REMOTE+folder+"/"
    files={name:get(prefix+name) for name in META}
    frames=csv.DictReader(io.StringIO(files["frames.csv"].decode("utf8")))
    times=[r["wallclock_iso"]for r in frames]
    poses=np.loadtxt(io.BytesIO(files["CameraTrajectory.txt"]),ndmin=2)
    K=np.load(io.BytesIO(files["data/intrinsics.npy"]),allow_pickle=False)
    assert K.shape==(3,3) and np.isfinite(K).all() and len(poses)>=COUNT
    pairs=list(match_frames(times,poses[:COUNT]))
    assert len(pairs)==COUNT and len({t for j,t,T in pairs})==COUNT
    manifest=[]
    index={}
    for name in FIELDS.values():
        url=TREE+folder+"/data/"+name+"?limit=500"
        for item in json.loads(get(url)):
            if item["path"].startswith(folder+"/") and item["path"].endswith(".png"):
                index[item["path"][len(folder)+1:]]=item["size"],item["lfs"]["oid"]
    planned={}
    for i,(j,t,T) in enumerate(pairs):
        test=i%4==3
        row=dict(index=i,role="query"if test else "map",time=float(poses[i,0]),pose=T.tolist())
        for channel in (("rgb","reference","mask")if test else ("rgb","depth")):
            name=f"data/{FIELDS[channel]}/{t}.png"
            size,h=index[name]
            dest=f"{scene}/{i:03d}_{channel}.png"
            row[channel]=dest
            planned[dest]=name,size,h
        manifest.append(row)
    return prefix,planned,dict(scene=scene,revision=REV,folder=folder,K=K.tolist(),frames=manifest,
          meta={k:sha(v)for k,v in files.items()},hashes={k:v[2]for k,v in planned.items()})


def emit(path,value):
    sys.stdout.buffer.write(json.dumps([path,sha(value),base64.b64encode(value).decode("ascii")]).encode()+b"\n")
    sys.stdout.buffer.flush()


def send(scene):
    prefix,items,manifest=request(scene)
    def acquire(dst):
        file,size,digest=items[dst]
        data=get(prefix+urllib.parse.quote(file))
        assert data.startswith(b"\x89PNG\r\n\x1a\n") and len(data)==size and digest==sha(data),file
        return dst,data
    with cf.ThreadPoolExecutor(4)as pool:
        for name,data in pool.map(acquire,items):
            emit(name,data)
    emit(scene+"/manifest.json",json.dumps(manifest,sort_keys=True,allow_nan=False).encode())


def accept(scene):
    os.umask(0o077)
    root=Path(os.environ["SG_RUN"])/"new_sources"
    (root/scene).mkdir(parents=True,exist_ok=True)
    entries={}
    for line in sys.stdin.buffer:
        name,digest,code=json.loads(line)
        assert re.fullmatch(scene+r"/(manifest\.json|[0-9]{3}_(rgb|depth|mask|reference)\.png)",name)
        data=base64.b64decode(code,validate=True)
        assert sha(data)==digest and len(data)<=4_000_000
        if name.endswith("json"):
            rec=json.loads(data)
            assert rec["revision"]==REV and rec["folder"]==SCENES[scene]
            assert rec["hashes"]==entries and len(entries)==54
        entries[name]=digest
        f=root/name
        if f.exists():
            assert sha(f.read_bytes())==digest
        else:
            f.with_suffix(".part").write_bytes(data)
            f.with_suffix(".part").replace(f)
    assert len(entries)==55
    print(scene,len(entries),entries[scene+"/manifest.json"])


if __name__=="__main__":
    op,key=sys.argv[1:]
    assert key in SCENES and op in ("send","receive")
    (send if op=="send"else accept)(key)
