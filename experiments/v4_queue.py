"""Finite experiment DAG. No wall clock kill; a successful job includes validated outputs."""
import concurrent.futures as cf
import fcntl
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time

ROOT = Path(os.environ["SG_RUN"])
CODE = Path(__file__).resolve().parents[1]


def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def atomic(p, data):
    tmp = p.with_suffix(p.suffix + ".part")
    tmp.write_text(json.dumps(data, sort_keys=True, allow_nan=False) + "\n")
    tmp.replace(p)


def run(group, jobs, workers=4):
    """jobs[name] = (dependencies, module, arguments, expected relative output paths)."""
    if not __debug__ or not 1 <= workers <= 6:
        raise ValueError("invalid execution mode")
    assert all(deps <= jobs.keys() and names for deps, _, _, names in jobs.values())
    lock = (ROOT/"log"/(group+".lock")).open("a")
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    commit = subprocess.check_output(["git","rev-parse","HEAD"],text=True).strip()
    done, failed, active = {}, {}, {}
    pending = set(jobs)

    def task(name):
        deps, module, args, names = jobs[name]
        command = [sys.executable, "-B", "-m", "experiments."+module, *args]
        dest = ROOT/"receipts"/(group+"_"+name+".json")
        inputs = dict(command=command, source=sha(CODE/"experiments"/(module+".py")),
                      upstream={k:done[k] for k in deps})
        def verify():
            files = [ROOT/x for x in names]
            assert all(p.is_file() and p.stat().st_size>1 for p in files)
            return {x:sha(ROOT/x) for x in names}
        if dest.exists():
            record = json.loads(dest.read_text())
            if record["inputs"]!=inputs or verify()!=record["outputs"] or record["exit"]!=0:
                raise ValueError("receipt mismatch, keep old run and use a new group")
            return sha(dest)
        if shutil.disk_usage(ROOT).free < 12*2**30:
            raise RuntimeError("insufficient disk headroom")
        stamp = time.time_ns()
        log = ROOT/"log"/(group+"_"+name+"_"+str(stamp)+".log")
        print("start",name,log.name,flush=True)
        with log.open("xb") as f:
            status = subprocess.run(command, stdout=f, stderr=subprocess.STDOUT).returncode
        result = dict(inputs=inputs, start=stamp, end=time.time_ns(), commit=commit,
                      exit=status, log=log.name, log_sha=sha(log))
        if status:
            atomic(log.with_suffix(".failure"),result)
            raise RuntimeError((status,log.name))
        atomic(dest, dict(result,outputs=verify()))
        return sha(dest)

    with cf.ThreadPoolExecutor(max_workers=workers) as pool:
        while pending or active:
            for name in sorted(pending):
                if jobs[name][0] & failed.keys():
                    failed[name]="blocked"
                    pending.remove(name)
                elif jobs[name][0] <= done.keys() and len(active)<workers:
                    active[pool.submit(task,name)]=name
                    pending.remove(name)
            if not active:
                if pending:
                    if not failed:
                        raise ValueError("dependency cycle")
                    failed.update({k:"blocked" for k in pending})
                break
            for f in cf.wait(active,return_when=cf.FIRST_COMPLETED).done:
                name=active.pop(f)
                try:
                    done[name]=f.result()
                    print("verified",name,flush=True)
                except Exception as e:
                    failed[name]=str(e)
                    print("failed",name,e,flush=True)
    atomic(ROOT/"receipts"/(group+".json"),dict(done=done,failed=failed))
    lock.close()
    if failed:
        raise SystemExit(1)
