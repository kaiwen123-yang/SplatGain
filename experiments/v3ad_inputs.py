"""Rebuild only missing even sensor timestamps in an isolated TUM replay directory."""
from pathlib import Path
from hashlib import sha256
import os
import json
import sys
import subprocess
import tarfile

from experiments.v3ad_sensor import INPUT,FAST,PUB,digest,publish,read,pairs

SIZES = {"1_desk2":349445005,"1_xyz":448204271,"1_room":782381450}
PRIOR_XYZ = "a0236d97b8c30cd93b653656d2b6c293ff7c982a4130ef2a1a8beecdb124ef98"


def acquire(s):
    if s not in SIZES:
        raise ValueError("unregistered public sequence")
    expected = SIZES[s]
    name = "rgbd_dataset_freiburg"+s
    old = (INPUT/name).resolve()
    stage = FAST/"even"
    stage.mkdir(exist_ok=True,parents=True)
    dest = stage/name
    dest.mkdir(exist_ok=True)
    assert dest.resolve()==dest and not dest.samefile(old)
    tasks = {}
    original,_ = pairs(old)
    for i,(_,_,packet) in enumerate(original):
        if i%2==0 or i%40==39:
            p = json.loads(packet)
            for k in ("rgb","depth"):
                tasks[p[k]] = i
    for n in ("rgb.txt","depth.txt","groundtruth.txt"):
        tasks[n] = -1
    known = {n for n in tasks if (old/n).is_file()}
    new = set(tasks)-known
    assert all(tasks[n]>=0 and tasks[n]%2==0 for n in new)
    path = stage/(name+".tgz.part")
    url = f"https://cvg.cit.tum.de/rgbd/dataset/freiburg1/{name}.tgz"
    if (PUB/f"{s}_input.csv").exists():
        prior, = read(PUB/f"{s}_input.csv")
        assert prior["bytes"]==str(expected) and all((dest/n).is_file() for n in tasks)
        aggregate = sha256()
        for item in sorted(tasks):
            aggregate.update(item.encode()+b"\0"+bytes.fromhex(digest(dest/item)))
        assert aggregate.hexdigest()==prior["selected"]
        return
    if not path.is_file() or path.stat().st_size<expected:
        subprocess.run(["curl","-fsSL","--proto","=https","--proto-redir","=https","-C","-",
             "--retry","5","--retry-all-errors","--connect-timeout","20","-o",path,url],check=True)
    assert path.resolve()==path and path.stat().st_size==expected
    checksum = digest(path)
    if s=="1_xyz":
        assert checksum==PRIOR_XYZ
    total = 0
    verified = set()
    with tarfile.open(path,mode="r|gz") as tar:
        for member in tar:
            root = Path(member.name)
            assert root.parts[0]==name and ".." not in root.parts
            assert member.isdir() or member.isfile()
            if not member.isfile():
                continue
            n = root.relative_to(name).as_posix()
            if n not in tasks:
                continue
            assert n not in verified and 0<member.size<4*1024*1024
            target = dest/n
            target.parent.mkdir(exist_ok=True)
            assert target.resolve()==target and target.is_relative_to(dest)
            with tar.extractfile(member) as source:
                content = source.read()
            assert len(content)==member.size
            if n in known:
                assert (old/n).read_bytes()==content
                if not target.exists():
                    os.link(old/n,target)
                assert target.samefile(old/n)
            elif not target.exists():
                temp = target.with_suffix(".new")
                temp.write_bytes(content)
                temp.replace(target)
                total += len(content)
            assert target.read_bytes()==content
            verified.add(n)
    assert verified==set(tasks) and pairs(dest)[0]==original
    h = sha256()
    for n in sorted(tasks):
        h.update(n.encode()+b"\0"+bytes.fromhex(digest(dest/n)))
    row = dict(scene=s,source=url,bytes=expected,sha256=checksum,frames=len(original),
               matched=len(tasks),shared=len(known),restored=len(new),
               new_bytes=sum((dest/x).stat().st_size for x in new),selected=h.hexdigest())
    publish(PUB,s+"_input",[row])
    print(row,flush=True)


if __name__=="__main__":
    PUB.mkdir(exist_ok=True,parents=True)
    acquire(sys.argv[1])
