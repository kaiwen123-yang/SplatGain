"""Run cold native tracking and K mapping with the same sources. No Python GPU runtime."""
import argparse
import hashlib
from pathlib import Path
import subprocess
import json
import time
import os


def digest(path):
    with path.open("rb")as f:
        return hashlib.file_digest(f,"sha256").hexdigest()


def execute(input_path,dest,tracker,mapper,weights,model_id,threads,steps,gain):
    if not 1<=threads<=64 or steps not in (4,6)or not 0.<=gain<=1. or len(model_id)!=64:
        raise ValueError("invalid workload")
    if any(not (input_path/name).is_file()for name in ("rgb.txt","depth.txt")):
        raise FileNotFoundError("missing registered RGB-D frames")
    dest.mkdir(parents=True,exist_ok=False)
    track=dest/"tracker"
    signal=dest/"completed"
    start=time.monotonic()
    command=[tracker,"--input",input_path,"--out",track,"--stride","4","--method","orb","--features","512",
             "--threads",str(threads),"--refit","direct","--alignment","symmetric"]
    process=[mapper,weights,track/"mav0",dest,signal,str(steps),str(gain),model_id]
    with (dest/"front.log").open("xb")as f,(dest/"forward.log").open("xb")as g:
        code=1
        with subprocess.Popen(process,stdout=g,stderr=subprocess.STDOUT)as infer:
            try:
                subprocess.run(command,stdout=f,check=True,
                          env=dict(os.environ,OMP_NUM_THREADS=str(threads),OMP_WAIT_POLICY="PASSIVE"))
                elapsed=time.monotonic()-start
                report=json.loads((dest/"front.log").read_text())
                if not 15<=report["scheduled"]==report["writes"]<=256:
                    raise RuntimeError("front end did not supply the full input")
                code=0
            finally:
                part=dest/"pending"
                part.write_text(str(code)+"\n")
                part.replace(signal)
        if infer.returncode:
            raise RuntimeError("native mapping did not finish")
    total=time.monotonic()-start
    first,second=[json.loads(row)for row in (dest/"forward.log").read_text().splitlines()if row.startswith("{")]
    if first["writes"]!=report["writes"]or second["views"]!=first["writes"]:
        raise ValueError("frame count mismatch")
    if second["model"]!=model_id or second["map_id"]!=digest(dest/"field.sg16"):
        raise ValueError("map or model changed")
    if second["n"]!=first["points"]or first["map_id"]!=digest(dest/"seed.sg16"):
        raise ValueError("incorrect seed")
    result=dict(**second,initial=first["map_id"],writes=first["writes"],sensor=first["sensor"],
        camera=first["camera_csv"],registration=digest(track/"registration.csv"),
        track_s=elapsed,all_s=total,steps=steps,gain=gain,threads=threads,tracker=digest(tracker),binary=digest(mapper))
    f=dest/"result.json"
    f.with_suffix(".part").write_text(json.dumps(result,allow_nan=False)+"\n")
    f.with_suffix(".part").replace(f)
    print(json.dumps(result))


if __name__=="__main__":
    os.umask(0o077)
    cli=argparse.ArgumentParser()
    for name in ("input","dest","tracker","mapper","weights"):
        cli.add_argument("--"+name,type=Path,required=True)
    cli.add_argument("--model-id",required=True)
    cli.add_argument("--threads",type=int,default=20)
    cli.add_argument("--steps",type=int,default=6)
    cli.add_argument("--gain",type=float,default=.85)
    opt=cli.parse_args()
    execute(opt.input,opt.dest,opt.tracker,opt.mapper,opt.weights,opt.model_id,opt.threads,opt.steps,opt.gain)
