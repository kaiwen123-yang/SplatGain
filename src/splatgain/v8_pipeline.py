"""Propagate each complete tracking result to one seed builder, independently of later tracks."""
from concurrent.futures import Future
import ctypes
import json
import os
import subprocess
import time
from .v7_stream import checked_stream, digest


def tracked(folder,dest,native,workers):
    tick=time.monotonic()
    dest.mkdir(parents=True,exist_ok=False)
    with (dest/"front.log").open("xb")as log:
        subprocess.run([native/"track","--input",folder,"--out",dest/"tracker","--stride","4",
                        "--method","orb","--features","512","--threads",str(workers),
                        "--refit","direct","--alignment","symmetric"],
                       env=dict(os.environ,OMP_NUM_THREADS=str(workers),OMP_WAIT_POLICY="PASSIVE"),
                       stdout=log,check=True)
    cost=time.monotonic()-tick
    info=json.loads((dest/"front.log").read_text())
    if not 7<=info["writes"]==info["scheduled"]<=1024:
        raise ValueError("unadmitted tracking input")
    return dest,native,info["writes"],cost


def seed(task:Future):
    dest,native,n,cost = task.result()
    start=time.monotonic()
    src=dest/"tracker/mav0"
    sensor=checked_stream(src/"coarse.bin",n)
    path=dest/"seed.sg16"
    make=ctypes.CDLL(str(native/"seed.so")).produce_seed
    make.argtypes=[ctypes.c_char_p,ctypes.c_char_p]+[ctypes.c_float]*4
    make.restype=ctypes.c_int
    if make(os.fsencode(src),os.fsencode(path),131.25,131.25,79.625,59.625):
        raise RuntimeError("initial reconstruction failed")
    elapsed=time.monotonic()-start
    return src,dict(sensor=sensor,camera=digest(src/"gt_trajectory.csv"),writes=n,scheduled=n,
                    track_s=cost,initial_s=elapsed,initial=digest(path),
                    registration=digest(dest/"tracker/registration.csv"))


def schedule(folders,destination,native,threads,tracker,builder):
    if not 1<=threads<=64:
        raise ValueError("invalid front-end concurrency")
    return [builder.submit(seed,tracker.submit(tracked,f,destination/f"{i:04d}",native,threads))
            for i,f in enumerate(folders)]
