"""Fetch only the official office streams. Extract disjoint writing and evaluation files without decoding images."""
import gzip
from hashlib import sha256
import json
import os
from pathlib import Path
import re
import sys
import tarfile
from unittest.mock import patch

from experiments import v8_icl_source as legacy
from experiments.v4_queue import ROOT,run,sha,atomic
from experiments.v4_controls import save

OFFICE=ROOT/"v9/office"
TRANSFER=OFFICE/"transport"
IDS=("0","1","2","3")
FIRST=(2,1,1,1)
LAST=(1508,965,880,1240)
LENGTHS=(108604,69891,64092,89389)
FILES=((504943631,925675886),(237882629,537116532),(301828475,541154482),(359817074,751751600))
MODES=("clean","noise")
TASKS=tuple(mode+j for mode in ("pose",*MODES)for j in IDS)


def slots(j):
    index=int(j)
    accept=range(FIRST[index],LAST[index]+1)
    writes=tuple(i for i in accept if i%8==1)
    query=tuple(i for i in accept if i%40==5)
    assert not set(writes)&set(query)
    return writes,query


def request(task):
    assert task in TASKS
    j=int(task[-1])
    if task.startswith("pose"):
        return f"VaFRIC/traj{j}.gt.freiburg",LENGTHS[j]
    noisy=task.startswith("noise")
    return f"traj{j}{'n'if noisy else ''}_frei_png.tar.gz",FILES[j][int(noisy)]


def register(task):
    j=task[-1]
    name,n=request(task)
    folder=OFFICE/task
    if task.startswith("pose"):
        from urllib.request import urlopen
        with urlopen(legacy.BASE+name,timeout=45) as response:
            assert response.status==200 and response.geturl().startswith("https://www.doc.ic.ac.uk/")
            content=response.read()
        assert len(content)==n
        values=[line.split()for line in content.splitlines()if line.strip()]
        assert all(len(row)==8 for row in values)
        assert [int(row[0])for row in values]==list(range(FIRST[int(j)],LAST[int(j)]+1))
        keys={"poses.txt":legacy.keep(folder/"poses.txt",content)}
        stamp=sha256(content).hexdigest()
        count=len(values)
        images=0
        low=FIRST[int(j)]
        high=LAST[int(j)]
        nw=nq=0
    else:
        with patch.object(legacy,"TRANSFER",TRANSFER):
            path=legacy.transfer(name,n)
        stamp=legacy.digest(path)
        write,query=map(set,slots(j))
        keys={}
        present={"rgb":set(),"depth":set()}
        count=0
        with gzip.open(path,"rb")as src:
            with tarfile.open(fileobj=src,mode="r|")as archive:
                for member in archive:
                    if not member.isfile():
                        continue
                    count+=1
                    raw=member.name.removeprefix("./")
                    # Keys are generated from a checked channel and decimal ID.
                    hit=re.fullmatch(r"(?:[^/]+/)?(rgb|depth)/([0-9]+)[.]png",raw)
                    if not hit:
                        continue
                    side,label=hit.groups()
                    idx=int(label)
                    assert idx not in present[side]
                    present[side].add(idx)
                    if idx in write:
                        role="write"
                        if task.startswith("noise") and side=="rgb":
                            continue
                    elif idx in query and task.startswith("clean"):
                        role="sealed"
                    else:
                        continue
                    assert 8<member.size<2**22
                    content=archive.extractfile(member).read()
                    assert len(content)==member.size and content[:8]==b"\x89PNG\r\n\x1a\n"
                    tag=f"{role}/{side}/{idx}.png"
                    keys[tag]=legacy.keep(folder/tag,content)
            while src.read(1024*1024):
                pass
        assert present["depth"]==present["rgb"] and write|query<=present["depth"]
        images=len(present["depth"])
        low,high=min(present["depth"]),max(present["depth"])
        nw,nq=len(write),len(query)if task.startswith("clean")else 0
        assert len(keys)==(2 if task.startswith("clean")else 1)*nw+2*nq
    info=dict(task=task,file=Path(name).name,bytes=n,sha256=stamp,entries=count,images=images,
              first=low,last=high,writes=nw,queries=nq,files=len(keys))
    out=folder/"manifest.json"
    if out.exists():
        assert json.loads(out.read_text())==dict(files=keys,source=info)
    else:
        atomic(out,dict(files=keys,source=info))
    print(info,flush=True)


def verify(task,role=None):
    assert task in TASKS and role in (None,"write","sealed")
    folder=OFFICE/task
    record=json.loads((folder/"manifest.json").read_text())
    for name,h in record["files"].items():
        if role is not None and not (name.startswith(role+"/")or name=="poses.txt"):
            continue
        p=folder/name
        assert p.is_file()and not p.is_symlink()and p.resolve().is_relative_to(folder.resolve())and sha(p)==h
    return record["source"]


def queue():
    # Acquisition uses no GPU and has no timing or fitting dependency.
    assert not (ROOT/"results/v9_office_source.csv").exists()
    jobs={k:(set(),"v9_office_source",[k],[f"v9/office/{k}/manifest.json"])for k in TASKS}
    run("v9_office_source",jobs,4)
    source=[verify(task)for task in TASKS]
    assert sum(q["writes"]for q in source)==2*sum(len(slots(j)[0])for j in IDS)
    save("v9_office_source",source)


if __name__=="__main__":
    os.umask(0o077)
    if len(sys.argv)==1:
        queue()
    else:
        _,task=sys.argv
        register(task)
