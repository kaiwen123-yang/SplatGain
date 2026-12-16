"""Measure actual GOFusion integration and shutdown identity, never external map input."""
from argparse import ArgumentParser
import csv
from hashlib import sha256
import json
import os
from pathlib import Path
import re
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT),str(ROOT/"src")]
from experiments.s8_trace_build import APP, REV


def align(stamps, log, counter):
    """Map logged integer nanoseconds to a unique input. Allow float timestamp rounding."""
    if not stamps or min([b-a for a,b in zip(stamps,stamps[1:])] or [1000]) <= 512:
        raise ValueError("ambiguous timestamp")
    def index(t):
        i = min(range(len(stamps)), key=lambda j:abs(int(t)-stamps[j]))
        if abs(int(t)-stamps[i])>256:
            raise ValueError("unexpected clock")
        return i
    entries = re.findall(r"SG8 (COUNT|RETURN|DROP) (\d+) (\d+)",log)
    counted, called, dropped = [],[],[]
    for kind, depth, other in entries:
        i = index(depth)
        if kind=="RETURN":
            if i!=index(other):
                raise ValueError("unpaired RGB and depth")
            called.append(i)
        elif kind=="DROP":
            dropped.append(i)
        else:
            counted.append(i)
            if int(other)!=len(counted):
                raise ValueError("out of order count")
    if (sorted(counted+dropped)!=list(range(len(stamps))) or len(counted)!=counter
            or called!=counted or counted!=sorted(counted)):
        raise ValueError(f"unreconciled trace: {called} {counted} {dropped}")
    return counted, dropped


def run(a):
    from experiments.s0_external import CLIPS, prepare, configure, Sequence, file_hash
    import numpy as np
    receipts = json.loads((ROOT/"results/s0/geometry.json").read_bytes())["clips"]
    app = (a.build/APP).resolve()
    app_hash = file_hash(app)
    a.folder.mkdir(parents=True,exist_ok=False)
    for n in a.names:
        record = receipts[n]["receipt"]
        path = a.folder.resolve()/n
        seq = Sequence(ROOT/"work"/CLIPS[n]/"sequence.json",1)
        first, hashes = prepare(seq,path,record["factor"])
        if seq.sha!=record["manifest"] or hashes!=record["inputs"] or record["source"]!=REV:
            raise ValueError("changed source or mapping input")
        with (path/"mav0/gt_trajectory.csv").open() as f:
            target = list(csv.reader(f))[1:]
        stamps = [int(v[0]) for v in target]
        for mode in ("rgb","dn"):
            out = path/mode
            cfg = out/"config"
            out.mkdir()
            files = configure(a.install/"src/GOFusion/config/tum_rgbd",cfg,first,mode,False)
            if files!=record["trials"][mode]["config"]:
                raise ValueError("changed external parameters")
            with (out/"run.log").open("xb") as log:
                subprocess.run([str(app),"--gt-poses","--headless",str(cfg/"okvis2.yaml"),
                                str(cfg/"se2.yaml"),str(path/"mav0"),str(out)],
                    cwd=out,stdout=log,stderr=subprocess.STDOUT,check=True,timeout=120,
                    env=dict(os.environ,OMP_NUM_THREADS="4",OPENBLAS_NUM_THREADS="1",
                             OPENCV_LOG_LEVEL="ERROR",GLOG_logtostderr="1"))
            summary, = out.glob("*run_summary.csv")
            with summary.open() as f:
                row, = csv.DictReader(f)
            with (out/"gt_trajectory.csv-gs.csv").open() as f:
                reported = list(csv.reader(f))[1:]
            if [int(r[0]) for r in reported]!=stamps:
                raise ValueError("incomplete pose stream")
            x,y = [np.array([r[1:8] for r in table],float) for table in (target,reported)]
            if (np.max(abs(x[:,:3]-y[:,:3]))>1e-4 or np.max(np.minimum(
                np.linalg.norm(x[:,3:]-y[:,3:],axis=1),np.linalg.norm(x[:,3:]+y[:,3:],axis=1)))>1e-4):
                raise ValueError("different given poses")
            log = (out/"run.log").read_text(errors="replace")
            counter = int(row["save_iteration_frames"])
            used,lost = align(stamps,log,counter)
            wait = re.findall(r"SG8 WAIT (\d+) (\d+) (\d+)",log)
            details = dict(drain=list(map(int,wait[0]))) if wait else {}
            if len(wait)>1:
                raise ValueError("duplicate shutdown")
            ids = [str(r["id"]) for r in seq.maps]
            print(n,mode,len(used),[ids[i] for i in lost],flush=True)
            yield dict(room=n,mode=mode,source=REV,binary=app_hash,manifest=seq.sha,**details,
                       given=ids,integrated=[ids[i] for i in used],shutdown=[ids[i] for i in lost],
                       rendered=len(list((out/"gs/rendered_rgb").glob("*.png"))),
                       points=int(row["final_global_gaussian_count"]),
                       input_digest=sha256("".join(hashes).encode()).hexdigest())


if __name__=="__main__":
    p = ArgumentParser(description=__doc__)
    for key in ("install","build","folder","output"):
        p.add_argument("--"+key,type=Path,required=True)
    p.add_argument("names",nargs="+",choices=("bonn","vista","vista_new","vista_b3"))
    a = p.parse_args()
    if a.output.exists():
        p.error("choose new receipt")
    rows = list(run(a))
    a.output.parent.mkdir(exist_ok=True,parents=True)
    with a.output.open("x",encoding="utf8") as stream:
        json.dump(rows,stream,separators=(",",":"))
        stream.write("\n")
