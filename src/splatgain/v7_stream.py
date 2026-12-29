"""Independent RGB-D recordings, one inference runtime. Front-end work can overlap model loading."""
import argparse
import ctypes
import hashlib
import json
import os
from pathlib import Path
import struct
import subprocess
import time
from concurrent.futures import ThreadPoolExecutor

POLICIES=("protected","links","light")


def digest(path):
    with open(path,"rb")as stream:
        return hashlib.file_digest(stream,"sha256").hexdigest()


def checked_stream(path,count):
    with open(path,"rb")as stream:
        header=stream.read(16)
        if len(header)!=16 or struct.unpack("<4I",header)!=(0x53474337,160,120,count):
            raise ValueError("misaligned low resolution sensor stream")
        if path.stat().st_size!=16+160*120*5*count:
            raise ValueError("incorrect size of sensor stream")
        h=hashlib.sha256()
        while chunk:=stream.read(1024*1024):
            h.update(chunk)
        return h.hexdigest()


def prep(folder,d,binroot,workers):
    start=time.monotonic()
    track=binroot/"track"
    library=binroot/"seed.so"
    d.mkdir(parents=True,exist_ok=False)
    with (d/"front.log").open("xb")as stream:
        subprocess.run([track,"--input",folder,"--out",d/"tracker","--stride","4","--method","orb",
             "--features","512","--threads",str(workers),"--refit","direct","--alignment","symmetric"],
             env=dict(os.environ,OMP_NUM_THREADS=str(workers),OMP_WAIT_POLICY="PASSIVE"),stdout=stream,check=True)
    tracked=time.monotonic()
    info=json.loads((d/"front.log").read_text())
    n=info["writes"]
    if not 7<=n<=1024:
        raise ValueError("number of admitted poses must be between 7 and 1024")
    src=d/"tracker/mav0"
    sensor=checked_stream(src/"coarse.bin",n)
    path=d/"seed.sg16"
    call=ctypes.CDLL(str(library)).produce_seed
    call.argtypes=[ctypes.c_char_p,ctypes.c_char_p]+[ctypes.c_float]*4
    call.restype=ctypes.c_int
    if call(os.fsencode(src),os.fsencode(path),131.25,131.25,79.625,59.625):
        raise RuntimeError("seed construction failed")
    ready=time.monotonic()
    return src,dict(sensor=sensor,camera=digest(src/"gt_trajectory.csv"),writes=n,scheduled=info["scheduled"],
                track_s=tracked-start,initial_s=ready-tracked,initial=digest(path),registration=digest(d/"tracker/registration.csv"))


def execute(folders,destination,build,weights,checksum,workers=16,policy="protected",pipeline=False,
            width=640,links=True):
    """A serial session reuses parameters but no camera, map, sensor or feature results."""
    entered=time.monotonic()
    if not 1<=workers<=64 or not folders or policy not in POLICIES or width not in (160,320,640):
        raise ValueError("invalid worker count, recordings or policy")
    if not weights.is_file()or len(checksum)!=64:
        raise ValueError("provide an inference bundle and its SHA-256")
    if any(not (s/k).is_file()for s in folders for k in ("rgb.txt","depth.txt")):
        raise ValueError("missing registered TUM camera records")
    folder=build/"stream_native"
    if not all((folder/k).is_file()for k in ("track","seed.so")):
        raise FileNotFoundError("build the resident mapping stages first")
    os.environ["SG_RUN"]=str(build)
    (build/"tmp").mkdir(exist_ok=True,parents=True)
    destination.mkdir(exist_ok=False,parents=True)
    def target(i):
        return destination/f"{i:04d}"
    rows=[]
    with ThreadPoolExecutor(max_workers=1)as executor:
        def schedule(i):
            return executor.submit(prep,folders[i],target(i),folder,workers)
        job=schedule(0)
        # Deliberately deferred: the raw tracker is already consuming sensor data.
        from .v7_service import initialize,load_weights,unpack_stream,map_inputs,decode,unpack
        import torch
        initialize()
        net=load_weights(weights,checksum)
        torch.cuda.synchronize()
        initialized=time.monotonic()
        for i in range(len(folders)):
            begin=time.monotonic() if i else entered
            if i and not pipeline:
                job=schedule(i)
            src,info=job.result()
            if pipeline and i+1<len(folders):
                job=schedule(i+1)
            d=target(i)
            opt=time.monotonic()
            c,z,k,T,e=unpack_stream(src)
            if len(T)!=info["writes"]:
                raise ValueError("sensor and camera counts differ")
            if width!=640:
                step=640//width
                c,z=c[:,1::step,1::step],z[:,1::step,1::step]
                k=[k[0]/step,k[1]/step,(k[2]-1)/step,(k[3]-1)/step]
            if not links:
                e=e[:0]
            g=unpack((d/"seed.sg16").read_bytes())
            payload=map_inputs(net,c,z,k,T,g,e,policy)
            p=d/"field.sgx"
            p.with_suffix(".part").write_bytes(payload)
            points=len(decode(payload))
            p.with_suffix(".part").replace(p)
            del c,z,T,e,g,payload
            result=dict(index=i,policy=policy,model=checksum,points=points,bytes=p.stat().st_size,
                     field=digest(p),**info)
            now=time.monotonic()
            result.update(map_s=now-opt,elapsed_s=now-begin,ready_s=now-entered)
            (d/"result.json").write_text(json.dumps(result,sort_keys=True)+"\n")
            rows.append(result)
            print(json.dumps(result,sort_keys=True),flush=True)
    final=dict(mode="overlap"if pipeline else "serial",model=checksum,policy=policy,width=width,links=links,
              load_s=initialized-entered,elapsed_s=time.monotonic()-entered,records=rows,
              tracker=digest(folder/"track"),mapper=digest(folder/"seed.so"))
    p=destination/"session.json"
    p.with_suffix(".part").write_text(json.dumps(final,sort_keys=True)+"\n")
    p.with_suffix(".part").replace(p)
    return final


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input",type=Path,nargs="+",required=True)
    parser.add_argument("--output",type=Path,required=True)
    parser.add_argument("--build-root",type=Path,required=True)
    parser.add_argument("--weights",type=Path,required=True)
    parser.add_argument("--sha256",required=True)
    parser.add_argument("--policy",choices=POLICIES,default="protected")
    parser.add_argument("--threads",type=int,default=16)
    parser.add_argument("--mapping-width",choices=(160,320,640),type=int,default=640,
          help="Tracking always uses native 640x480. Mapping consumes only this grid.")
    parser.add_argument("--no-links",action="store_true",help="Omit registration matches from the map backend")
    parser.add_argument("--pipeline",action="store_true",
         help="Overlap the next recording's preparation, invalid for serial per-recording latency")
    args=parser.parse_args()
    os.umask(0o077)
    execute([s.resolve()for s in args.input],args.output.resolve(),args.build_root.resolve(),
           args.weights.resolve(),args.sha256,args.threads,args.policy,args.pipeline,args.mapping_width,not args.no_links)


if __name__=="__main__":
    main()
