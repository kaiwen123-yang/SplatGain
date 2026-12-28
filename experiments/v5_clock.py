"""Raw sensor through cold executable, training-free at deployment. No packet or map cache."""
import csv
import json
import os
from pathlib import Path
import resource
import subprocess
import sys
import time

HERE=Path(os.environ["SG_RUN"])
V3=Path(os.environ["SG_V3"])
V4=Path(os.environ["SG_V4"])
STORE=HERE/"process"
FRONT=V4/"native/sgtrack"
SEED=V3/"consensus/native/sgmap"
VERSION=os.environ.get("SG_CLOCK_SYSTEM","v5")
assert VERSION in ("v5","v6")
WEIGHTS=HERE/("model/aligned_11/net.pt" if VERSION=="v6" else "competitive/trained/joint_11/net.pt")


def execute(d,stage):
    # Launch the same raw frontend while Python loads the learned weights.
    front_start=time.monotonic()
    register=subprocess.Popen(stage,cwd=d,env=dict(os.environ,OMP_NUM_THREADS="20",OMP_WAIT_POLICY="PASSIVE"),
                               stdout=(d/"track.log").open("xb"))
    try:
        import numpy as np
        import torch
        from experiments.v4_sources import preload
        from experiments.v5_packets import build
        from splatgain.v5_compete import WitnessUpdate
        from experiments.v5_witness import observe
        from experiments.v5_delivery import predict
        from splatgain.v5_wire import encode
        from splatgain.v3x_compact import unpack
        from splatgain.v3aq_input import ingest
        torch.set_num_threads(1)
        preload()
        if VERSION=="v6":
            from splatgain.v6_relation import RelationUpdate
            from experiments.v6_data import prepare
            net=RelationUpdate("aligned")
        else:
            net=WitnessUpdate("joint")
        net.load_state_dict(torch.load(WEIGHTS,map_location="cpu",weights_only=True,mmap=True))
        net=net.eval().cuda()
        import_start=time.monotonic()
    finally:
        code=register.wait()
    assert code==0
    incoming=d/"tracker/mav0"
    start=time.monotonic()
    out=d/"seed.sg16"
    result=json.loads(subprocess.check_output([SEED,"--input",incoming,"--out",out,"--stride","4",
                    "--steps","3","--visibility","6,1,12,1,1.25,2,3","--consensus","3,2,0.40"]))
    seeded=time.monotonic()
    (_,_,poses,k),meta=ingest(incoming)
    assert result["sensor"]==meta["sensor"] and result["camera_csv"]==meta["camera"]
    data=np.memmap(incoming/"fine.bin",offset=24,mode="r",
         dtype=[("rgb","u1",(480,640,3)),("z","<u2",(480,640))])
    assert len(data)==len(poses)
    c,z=data["rgb"],data["z"]
    intr=[525.,525.,319.5,239.5]
    g=unpack(out.read_bytes())
    with torch.inference_mode():
        if VERSION=="v6":
            b=prepare(c,z,intr,poses,g)
            fields=time.monotonic()  # Includes all view measurements.
        else:
            b={k:v.cuda() for k,v in build(c,z,intr,poses,g).items()}
            fields=time.monotonic()
            b["witness"]=observe(b,c,z,intr,poses).cuda()
        measured=time.monotonic()
        predicted,_,_,_=predict(b,net,"on")
        n=len(g)
        keep=predicted[n:,10]*255>.5
        points=torch.cat([predicted[:n],predicted[n:][keep]],0).cpu().numpy()
        complete=time.monotonic()
        (d/"field.sgx").write_bytes(encode(points))
    print(json.dumps(dict(sensor=result["sensor"],camera=result["camera_csv"],writes=len(poses),
                  points=len(points),import_s=import_start-front_start,preliminary_s=seeded-start,
                  source_s=fields-seeded,witness_s=measured-fields,infer_s=complete-measured,
                  encode_s=time.monotonic()-complete)))


def measure():
    import fcntl
    import psutil
    import pynvml as nv
    from experiments import v4_clock as prior
    from experiments.v4_sources import TUM,sha,read
    from experiments.v3ad_sensor import source_folder
    from experiments.v4_controls import save
    from experiments.v4_queue import atomic
    lock=(HERE/"log/meter.lock").open("a")
    fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    prior.STORE=STORE
    nv.nvmlInit()
    gpu=nv.nvmlDeviceGetHandleByIndex(0)
    output=[]
    for j in range(3):
        for l in range(4):
            s=TUM[(j+l)%4]
            for a in ((VERSION,"go") if (j+l)%2==0 else ("go",VERSION)):
                d=prior.location(s,a,j)
                if a=="go":
                    r=prior.cold(s,a,j,len(output),nv,gpu)
                elif (d/"done.json").is_file():
                    r=json.loads((d/"done.json").read_text())
                    assert r["map_id"]==sha(d/"field.sgx")
                else:
                    d.mkdir(parents=True,exist_ok=False)
                    register=[str(FRONT),"--input",str(source_folder(s,4)),"--out",str(d/"tracker"),
                          "--stride","4","--method","orb","--features","512","--threads","20",
                          "--refit","direct","--alignment","symmetric"]
                    f=d/"runtime.log"
                    before=resource.getrusage(resource.RUSAGE_CHILDREN)
                    meters=[]
                    with f.open("xb") as log:
                        start=time.monotonic()
                        proc=subprocess.Popen([sys.executable,"-B","-m","experiments.v5_clock","worker",str(d),*register],
                                     stdout=log,stderr=subprocess.STDOUT)
                        while proc.poll() is None:
                            try:
                                root=psutil.Process(proc.pid)
                                tasks=[root,*root.children(recursive=True)]
                                ids={p.pid for p in tasks}
                                peers=nv.nvmlDeviceGetComputeRunningProcesses(gpu)
                                meters.append((sum(p.usedGpuMemory for p in peers if p.pid in ids),
                                       sum(p.usedGpuMemory for p in peers if p.pid not in ids),
                                       sum(p.memory_info().rss for p in tasks)))
                            except psutil.NoSuchProcess:
                                pass
                            time.sleep(.01)
                    elapsed=time.monotonic()-start
                    after=resource.getrusage(resource.RUSAGE_CHILDREN)
                    assert meters and proc.returncode==0,(s,j,proc.returncode)
                    info=json.loads(f.read_text().strip().splitlines()[-1])
                    own,other,rss=zip(*meters)
                    src=d/"tracker/mav0"
                    ref,=read(prior.TRACK/"external"/s/"chain.csv")
                    assert sha(d/"tracker/registration.csv")==ref["raw_path_sha"]
                    assert info["camera"]==sha(prior.incoming(s)/"gt_trajectory.csv")
                    assert info["sensor"]==ref["sensor"] and info["writes"]==int(ref["writes"])
                    from experiments.v4_clock import verify_fine
                    from unittest.mock import patch
                    import hashlib
                    h=hashlib.sha256()
                    with (src/"fine.bin").open("rb") as data:
                        data.read(24)
                        while buf:=data.read(1<<22):
                            h.update(buf)
                    with patch.object(prior,"ROOT",V4):
                        verify_fine(s,src/"fine.bin",dict(writes=info["writes"],detail=3,fine_data=h.hexdigest()))
                    r=dict(scene=s,arm=a,rep=j,order=len(output),process_s=elapsed,
                           cpu_s=after.ru_utime+after.ru_stime-before.ru_utime-before.ru_stime,
                           peak_mib=max(own)/2**20,concurrent=int(max(other)>0),rss_bytes=max(rss),
                           output_bytes=(d/"field.sgx").stat().st_size,map_id=sha(d/"field.sgx"),
                           tracker=sha(FRONT),params=sha(WEIGHTS),**info)
                    atomic(d/"done.json",r)
                    print(s,a,j,elapsed,r["peak_mib"])
                assert r["order"]==len(output)
                keys="scene arm rep order process_s cpu_s peak_mib concurrent rss_bytes output_bytes map_id tracker params sensor camera writes points"
                output.append({k:r[k] for k in keys.split()})
    nv.nvmlShutdown()
    assert len(output)==24
    save("process",output)


def readout(s):
    import torch
    from experiments import v4_clock as prior,v4_read as view
    from experiments.v4_sources import read,sha
    from experiments.v4_controls import save
    from splatgain.v5_wire import decode
    from unittest.mock import patch
    prior.STORE=STORE
    table=[q for q in read(HERE/"results/process.csv") if q["scene"]==s]
    assert len(table)==6
    fields=[]
    for r in table:
        j=int(r["rep"])
        path=prior.artifact(s,"go",j) if r["arm"]=="go" else prior.location(s,VERSION,j)/"field.sgx"
        fields.append((r["arm"]+"_"+r["rep"],path,r["map_id"]))
    with patch.object(view,"unpack",decode):
        rows=view.evaluate(s,fields,STORE/"views"/s,"symmetric")
    for r,q in zip(rows,table,strict=True):
        r.update(arm=q["arm"],rep=q["rep"])
    save("actual_"+s,rows)


if __name__=="__main__":
    os.umask(0o077)
    if sys.argv[1:]==["--readback"]:
        from experiments.v4_queue import run,sha
        from experiments.v4_sources import TUM
        from experiments.v5_audit import table,read
        receipt=json.loads((HERE/"receipts/clock_measure.json").read_text())
        assert receipt["exit"]==0 and receipt["outputs"]["results/process.csv"]==sha(HERE/"results/process.csv")
        run("reread",{s:(set(),"v5_clock",[s],["results/actual_"+s+".csv"])for s in TUM},4)
        table(HERE/"results","actual",[q for s in TUM for q in read(HERE/"results"/("actual_"+s+".csv"))])
    elif sys.argv[1:]:
        if sys.argv[1]=="worker":
            execute(Path(sys.argv[2]),sys.argv[3:])
        elif sys.argv[1]=="measure":
            measure()
        else:
            readout(sys.argv[1])
    else:
        from experiments.v4_queue import run
        from experiments.v4_sources import TUM
        from experiments.v5_audit import table,read
        jobs={"measure":(set(),"v5_clock",["measure"],["results/process.csv"])}
        for s in TUM:
            jobs[s]=({"measure"},"v5_clock",[s],["results/actual_"+s+".csv"])
        run("clock",jobs,4)
        table(HERE/"results","actual",[q for s in TUM for q in read(HERE/"results"/("actual_"+s+".csv"))])
