"""Read official ICL-NUIM archives once. Keep only selected PNGs, calibration and an auditable manifest."""
from hashlib import sha256
from pathlib import Path
import fcntl
import gzip
import json
import os
import re
import sys
import tarfile
import time
from urllib.request import Request,urlopen

from experiments.v4_queue import ROOT,run,atomic,sha
from experiments.v4_controls import save

BASE="https://www.doc.ic.ac.uk/~ahanda/"
HOME=ROOT/"icl"
TRANSFER=HOME/"transport"
IDS=tuple(str(i) for i in range(4))
MODES=("clean","noise")
LENGTH=(1508,965,880,1240)
ARCHIVES=((711444709,940525575),(473108638,612790800),(429825445,561673980),(559105573,757097212))
MESH="VaFRIC/living_room_obj_mtl.tar.gz"
POSES=((172216,108786),(109047,70986),(100295,63739),(140390,89038))
TASKS=("mesh",*("pose"+j for j in IDS),*(kind+j for j in IDS for kind in MODES))


def slots(j):
    n=LENGTH[int(j)]
    a=tuple(range(1,n+1,8))
    q=tuple(range(5,n+1,40))
    assert not set(a).intersection(q)
    return a,q


def requests_for(task):
    if task=="mesh":
        return [(MESH,7408671)]
    i=int(task[-1])
    if task.startswith("pose"):
        return [(f"VaFRIC/livingRoom{i}"+e,v) for e,v in zip(("n.gt.sim",".gt.freiburg"),POSES[i],strict=True)]
    key=MODES.index(task[:-1])
    return [(f"living_room_traj{i}"+("n" if key else "")+"_frei_png.tar.gz",ARCHIVES[i][key])]


def transfer(name,n):
    dest=TRANSFER/Path(name).name
    dest.parent.mkdir(exist_ok=True,parents=True)
    with dest.with_suffix(dest.suffix+".lock").open("a")as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        return receive(name,n,dest)


def receive(name,n,dest):
    if dest.is_file():
        assert not dest.is_symlink() and dest.stat().st_size==n
        return dest
    part=dest.with_suffix(dest.suffix+".part")
    assert not part.is_symlink()
    offset=part.stat().st_size if part.is_file() else 0
    assert 0<=offset<=n
    attempts=0
    while offset<n:
        start=offset
        try:
            end=min(n,start+32*1024**2)-1
            req=Request(BASE+name,headers={"Range":f"bytes={start}-{end}","Accept-Encoding":"identity"})
            with urlopen(req,timeout=75) as response:
                if response.status!=206 or response.headers.get("Content-Range")!=f"bytes {start}-{end}/{n}":
                    raise ValueError("server changed range or file length")
                assert response.geturl().startswith("https://www.doc.ic.ac.uk/")
                with part.open("ab")as f:
                    while offset<=end:
                        block=response.read(min(end+1-offset,2**19))
                        if not block:
                            raise OSError("interrupted response")
                        assert f.write(block)==len(block)
                        offset+=len(block)
            print(dest.name,offset,n,flush=True)
            attempts=0
        except (OSError,EOFError) as exc:
            if offset==start:
                attempts+=1
            else:
                attempts=0
            print(dest.name,type(exc).__name__,offset,n,flush=True)
            if attempts>=9:
                raise
            time.sleep(min(25.,1.7**attempts))
    assert part.stat().st_size==n and not dest.exists()
    part.rename(dest)
    return dest


def digest(path):
    with path.open("rb")as f:
        import hashlib
        return hashlib.file_digest(f,"sha256").hexdigest()


def keep(path,buf):
    path.parent.mkdir(exist_ok=True,parents=True)
    if path.exists():
        assert path.is_file() and not path.is_symlink() and path.read_bytes()==buf
    else:
        with path.open("xb") as f:
            f.write(buf)
    checksum=sha256(buf).hexdigest()
    assert sha(path)==checksum
    return checksum


def archive(task,path):
    mesh=task=="mesh"
    if not mesh:
        j=task[-1]
        writes,queries=slots(j)
        chosen=set(writes)|set(queries)
    destination=HOME/task
    files={}
    observed={"rgb":set(),"depth":set()}
    total=0
    size=0
    other=[]
    with gzip.open(path,"rb")as f:
        with tarfile.open(fileobj=f,mode="r|")as archive:
            for item in archive:
                if not item.isfile():
                    continue
                total+=1
                size+=item.size
                key=item.name.removeprefix("./")
                if mesh:
                    if key!="living-room.obj":
                        continue
                    assert 5000000<item.size<6000000
                else:
                    hit=re.fullmatch(r"(rgb|depth)/([0-9]+)[.]png",key)
                    if hit:
                        side,stamp=hit.groups()
                        idx=int(stamp)
                        assert idx not in observed[side]
                        observed[side].add(idx)
                        if idx not in chosen:
                            continue
                        key=side+"/"+str(idx)+".png"
                    elif key in ("associations.txt","association.txt","rgb.txt","depth.txt","groundtruth.txt"):
                        other.append(key)
                    else:
                        continue
                    assert 0<item.size<(2**22)
                assert key not in files
                value=archive.extractfile(item).read()
                assert len(value)==item.size
                if key.endswith(".png"):
                    assert value[:8]==b"\x89PNG\r\n\x1a\n"
                files[key]=keep(destination/key,value)
        # Force verification of the final gzip member CRC and the uncompressed length.
        while f.read(1024*1024):
            pass
    if mesh:
        assert set(files)=={"living-room.obj"}
        return files,dict(members=total,expanded=size,images=0,first=0,last=0,writes=0,queries=0)
    ledge=observed["rgb"]
    assert ledge==observed["depth"] and chosen<=ledge
    assert min(ledge)>=0 and len(ledge)>0 and len(files)==2*len(chosen)+len(other)
    return files,dict(members=total,expanded=size,images=len(ledge),first=min(ledge),last=max(ledge),
                      writes=len(writes),queries=len(queries))


def acquire(task):
    assert task in TASKS
    rows=[]
    outputs={}
    for p,n in requests_for(task):
        path=transfer(p,n)
        if task.startswith("pose"):
            value=path.read_bytes()
            sim=p.endswith(".sim")
            lines=[q.split() for q in value.splitlines() if q.strip()]
            assert len(lines)==LENGTH[int(task[-1])]*(3 if sim else 1)
            assert all(len(t)==(4 if sim else 8) for t in lines)
            if not sim:
                assert [int(t[0]) for t in lines]==list(range(1,len(lines)+1))
            k="global.txt" if sim else "tum.txt"
            outputs[k]=keep(HOME/task/k,value)
            metrics=dict(members=1,expanded=n,images=0,first=0,last=0,writes=0,queries=0)
        else:
            found,metrics=archive(task,path)
            outputs.update(found)
        rows.append(dict(task=task,file=Path(p).name,bytes=n,sha256=digest(path),**metrics))
    item=HOME/task/"manifest.json"
    data=dict(files=outputs,source=rows)
    if item.exists():
        assert json.loads(item.read_text())==data
    else:
        atomic(item,data)
    print(rows,flush=True)


def verify(task):
    destination=HOME/task
    rec=json.loads((destination/"manifest.json").read_text())
    for name,checksum in rec["files"].items():
        f=destination/name
        assert f.resolve().is_relative_to(destination.resolve()) and f.is_file() and not f.is_symlink()
        assert sha(f)==checksum
    return rec["source"]


def queue():
    jobs={k:(set(),"v8_icl_source",[k],[f"icl/{k}/manifest.json"]) for k in TASKS}
    run("icl_source",jobs,5)
    rows=[row for k in TASKS for row in verify(k)]
    assert len(rows)==17
    save("icl_source",rows)


def stream():
    """Optional input transport. The normal queue takes over any unfinished object on disconnect."""
    expected={name:n for key in TASKS if key[:-1] in MODES for name,n in requests_for(key)}
    TRANSFER.mkdir(exist_ok=True,parents=True)
    locks={}
    files={}
    for name,n in sorted(expected.items()):
        p=TRANSFER/name
        f=p.with_suffix(p.suffix+".lock").open("a")
        try:
            fcntl.flock(f,fcntl.LOCK_EX|fcntl.LOCK_NB)
        except BlockingIOError:
            f.close()
            continue
        if p.exists():
            assert p.stat().st_size==n
            f.close()
            continue
        part=p.with_suffix(p.suffix+".part")
        assert not part.is_symlink()
        offset=part.stat().st_size if part.exists() else 0
        if offset>=n:
            f.close()
            continue
        locks[name]=f
        files[name]=(offset,n)
    print(json.dumps(files),flush=True)
    while locks:
        line=sys.stdin.buffer.readline(1024)
        if not line:
            return
        name,start,size,checksum=json.loads(line)
        assert name in locks and 0<size<=16*1024**2 and start==files[name][0]
        stop=start+size
        assert stop<=expected[name]
        content=sys.stdin.buffer.read(size)
        assert len(content)==size and sha256(content).hexdigest()==checksum
        p=TRANSFER/name
        part=p.with_suffix(p.suffix+".part")
        with part.open("ab")as sink:
            assert sink.tell()==start and sink.write(content)==size
        assert part.stat().st_size==stop
        files[name]=(stop,expected[name])
        if stop==expected[name]:
            assert not p.exists()
            part.rename(p)
            locks.pop(name).close()
        print(stop,flush=True)


if __name__=="__main__":
    os.umask(0o077)
    if sys.argv[1:]==["--stream"]:
        stream()
    else:
        acquire(sys.argv[1]) if sys.argv[1:] else queue()
