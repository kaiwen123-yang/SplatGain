"""Check the official ETH3D RGB-D and mono components in-place. No archive extraction."""
from pathlib import Path
import os
import subprocess as sp
import zipfile
import csv
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
from pathlib import PurePosixPath
import numpy as np
import cv2

from experiments.v3h_stream_report import publish,read
from experiments.v3h_render import digest

ORIGIN = "https://www.eth3d.net/data/slam/datasets/"
FILES = {"cables_3":(313,114471353,45681023),"camera_shake_1":(318,106906542,38082444),
         "planar_2":(630,313343035,44892139),"large_loop_1":(1511,489542109,173435167)}
ROOT = Path(os.environ["BASE"])/"eth"
INPUT = ROOT/"source"
PUB = Path(__file__).resolve().parents[1]/"results/eth"


def path(s,key):
    if s not in FILES or key not in ("rgbd","mono"):
        raise ValueError("unknown benchmark component")
    return INPUT/f"{s}_{key}.zip"


def acquire(request):
    s,key = request
    target = path(s,key)
    length = FILES[s][1 if key=="mono" else 2]
    transfer = target.with_suffix(".zip.part")
    if not target.is_file():
        if not transfer.exists() or transfer.stat().st_size<length:
            sp.run(["curl","-fsSL","--proto","=https","--proto-redir","=https","--retry","4",
                    "--retry-all-errors","--connect-timeout","20","-C","-","-o",transfer,
                    ORIGIN+target.name],check=True)
        if transfer.stat().st_size!=length:
            raise ValueError("length mismatch")
        src = transfer
    else:
        src = target
    assert src.stat().st_size==length and src.is_file() and src.resolve()==src
    with zipfile.ZipFile(src) as f:
        entries = f.infolist()
        names = set()
        assert len(entries)<10*FILES[s][0] and sum(v.file_size for v in entries)<12*length
        for v in entries:
            item = PurePosixPath(v.filename)
            assert item.parts[0]==s and ".." not in item.parts and item not in names
            assert item.suffix in ("",".png",".txt")
            names.add(item)
        assert f.testzip() is None
        kind = "rgb" if key=="mono" else "depth"
        count = sum(u.suffix==".png" and u.parent.name==kind for u in names)
        assert count==FILES[s][0],(s,key,count,FILES[s][0])
        first = min(u.as_posix() for u in names if u.suffix==".png" and u.parent.name==kind)
        image = cv2.imdecode(np.frombuffer(f.read(first),"u1"),cv2.IMREAD_UNCHANGED)
        H,W = image.shape[:2]
        assert (kind=="depth")==(image.dtype==np.uint16)
        print(s,key,len(entries),count,image.shape,[str(k) for k in names if k.suffix==".txt"],flush=True)
    if src==transfer:
        assert not target.exists()
        transfer.rename(target)
    return dict(sequence=s,part=key,source=ORIGIN+target.name,frames=count,width=W,height=H,bytes=length,
                sha256=digest(target),zip_members=len(entries),zip_crc="verified")


def main():
    cv2.setNumThreads(1)
    INPUT.mkdir(exist_ok=True,parents=True)
    PUB.mkdir(exist_ok=True,parents=True)
    with ThreadPoolExecutor(max_workers=3) as pool:
        tasks = [(s,k) for s in FILES for k in ("rgbd","mono")]
        table = list(pool.map(acquire,tasks))
    assert len(table)==8
    for s in FILES:
        assert len({(x["width"],x["height"]) for x in table if x["sequence"]==s})==1
    publish(PUB,"inputs",table)


if __name__=="__main__":
    main()
