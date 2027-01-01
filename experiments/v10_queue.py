"""Independent finite tmux jobs with immutable content receipts. No wall-time limit."""
import csv
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time
from experiments.v10_protocol import CASES, check_code, digest, record, run_root, seal, verify


def checked(root,name):
    tag=root/"status"/(name+".json")
    info=json.loads(tag.read_text())
    if info["stage"]!=name or info["exit"]!=0 or info["revision"]!=digest(root/"revision.json"):
        raise RuntimeError("failed or foreign receipt "+name)
    metadata=verify(root/name,info["seal"])
    assert metadata["stage"]==name and metadata["commit"]==info["commit"]
    return info


def await_stages(root,names):
    for name in names:
        tag=root/"status"/(name+".json")
        while not tag.exists():
            if subprocess.call(["tmux","has-session","-t","="+root.name+"_"+name],
                               stderr=subprocess.DEVNULL) and not tag.exists():
                raise RuntimeError("lost prerequisite "+name)
            time.sleep(3)
        checked(root,name)


def validate_table(path,task):
    from experiments.v10_maps import ARMS
    with (path/"quality.csv").open() as f:
        rows=list(csv.DictReader(f))
    target={(s,a,r,b) for s in CASES[task] for a in ARMS[task] for r in ("expected","band_ray")
            for b in (("held","query") if task in "AB" else ("query",))}
    stamps=json.loads((path/"maps.json").read_text())
    assert set(stamps)==set(CASES[task])
    for s,h in stamps.items():
        verify(path/s,h)
    assert len(rows)==len(target)
    for row in rows:
        target.remove(tuple(row[k] for k in ("scene","arm","reader","subset")))
        assert row["task"]==task
        assert int(row["valid"])==sum(int(row[k])for k in ("ok10","close","distant","miss"))>0
        assert int(row["hits"])==sum(int(row[k])for k in ("ok2","near2","far2"))
    assert not target


def execute(name,root):
    if name in CASES:
        from experiments.v10_maps import stage
        stage(name,root)
        validate_table(root/name,name)
    else:
        from experiments.v10_next import dispatch
        dispatch(name,root)


def worker(name):
    root=run_root()
    tag=root/"status"/(name+".json")
    assert not tag.exists() and not (root/name).exists() and name.isalnum()
    info=dict(stage=name,start_ns=time.time_ns(),exit=1,revision=digest(root/"revision.json"))
    try:
        lock=check_code(root)
        info["commit"]=subprocess.check_output(["git","rev-parse","HEAD"],text=True).strip()
        if shutil.disk_usage(root).free<12*2**30:
            raise RuntimeError("low storage")
        print("started",name,lock["commit"],info["commit"],flush=True)
        execute(name,root)
        check_code(root)
        info["seal"]=seal(root/name,dict(stage=name,commit=info["commit"]))
        info["exit"]=0
    finally:
        info["end_ns"]=time.time_ns()
        record(tag,info)
    print("verified",name,flush=True)


def launch(root,name):
    assert name.isalnum() and not (root/name).exists()
    log=root/"logs"/(name+".log")
    if log.exists() or (root/"status"/(name+".json")).exists():
        raise FileExistsError(name)
    subprocess.run(["tmux","new-session","-d","-s",root.name+"_"+name,"-c",os.getcwd(),
                    "bash","experiments/v10_tmux.sh",root.name,name],check=True)


def main(args):
    if not __debug__:
        raise RuntimeError("assertions required")
    os.umask(0o077)
    root=run_root()
    if args==["start"]:
        from experiments.v10_setup import initialize
        assert not subprocess.check_output(["git","status","--porcelain"])
        assert (root.parent/"receipts/v9_clock.exit").read_text().strip()=="0"
        assert (root.parent/"receipts/v9_partition_maps.exit").read_text().strip()=="0"
        root.mkdir(exist_ok=False)
        (root/"logs").mkdir()
        (root/"status").mkdir()
        initialize(root)
        for key in CASES:
            launch(root,key)
    elif args==["follow"]:
        check_code(root)
        assert not subprocess.check_output(["git","status","--porcelain"])
        from experiments.v10_next import follow
        follow(root)
    elif args==["status"]:
        for f in sorted((root/"logs").glob("*.log")):
            tag=root/"status"/(f.stem+".json")
            if tag.exists():
                info=json.loads(tag.read_text())
                print(f.stem, "failed" if info["exit"] else "verified",info["commit"][:8])
            else:
                active=subprocess.call(["tmux","has-session","-t","="+root.name+"_"+f.stem],
                                       stderr=subprocess.DEVNULL)==0
                print(f.stem,"running" if active else "missing",f.stat().st_size)
    elif len(args)==2 and args[0]=="worker":
        worker(args[1])
    else:
        raise ValueError("expected start, follow, status, or worker STAGE")


if __name__=="__main__":
    main(sys.argv[1:])
