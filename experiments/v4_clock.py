"""Paired cold processes, followed by a separate reread of all timed maps."""
import fcntl
import resource
import shutil
import sys
import time
from statistics import median,mean
from experiments.v4_native import BIN,FRONT,command,incoming,weights
from experiments.v4_sources import *
from experiments.v4_queue import atomic,run
from experiments.v4_controls import save

STORE=ROOT/"time"
ORIGINAL=V3/"symmetric/native/sgtrack"
TRACK=V3/"shared_front/sources/symmetric"
OLD=V3/"compressed/native/sgrev"
ORDER=("v4","go","v3")
DETAIL_MODE=3


def verify_fine(s,path,record):
    """Compare raw bytes against the writer and masked bytes against the isolation arm."""
    info=json.loads((ROOT/"run/native1"/s/"joint.json").read_text())
    frozen=ROOT/"run/native1"/s/"fine.bin"
    raw=hashlib.sha256()
    effective=hashlib.sha256()
    rejected=0
    with path.open("rb") as a,frozen.open("rb") as b:
        assert a.read(24)==b.read(24)
        for _ in range(int(record["writes"])):
            c,z=a.read(921600),a.read(614400)
            assert len(c)==921600 and len(z)==614400 and b.read(len(c))==c
            raw.update(c);raw.update(z)
            depth=np.frombuffer(z,"<u2").copy()
            invalid=(depth<1500)|(depth>40000)
            rejected+=np.count_nonzero(invalid&(depth!=0))
            depth[invalid]=0
            assert b.read(len(z))==depth.tobytes()
            effective.update(c);effective.update(depth.tobytes())
        assert not a.read(1) and not b.read(1)
    assert raw.hexdigest()==record["fine_data"] and record["detail"]==DETAIL_MODE
    assert effective.hexdigest()==info["fine_data"]
    print("raw out-of-band measurements",s,rejected)
    return effective.hexdigest()


def location(s,a,j):
    return STORE/"raw"/("r"+str(j))/s/a


def artifact(s,a,j):
    d=location(s,a,j)
    if a=="go":
        f,=(d/"goRun/gs/merged").glob("*/point_cloud.ply")
        return f
    return d/"return/field.sg16"


def cold(s,a,j,order,nv,gpu):
    from experiments import v3ag_clock as bench,v3bh_pipeline as pipeline
    from experiments.v3ad_baseline import files
    from experiments.v3af_clock import PARAMS,CONFIG
    from experiments.eth_audit import compare
    assert sha(ORIGINAL)=="c90c51859aa81237a0902f3b28c9378022053d99eb42870f554a7e9cbb306573"
    assert sha(OLD)=="3be9b6700dfaf1de8b3f4bcb87d49c4f26c95b071caba91e686ea62b4fafd18f"
    if shutil.disk_usage(ROOT).free<12*2**30:
        raise RuntimeError("disk reserve")
    d=location(s,a,j)
    final=d/"done.json"
    track=FRONT if a=="v4" else ORIGINAL
    exe=BIN if a=="v4" else OLD
    header,=read(TRACK/"external"/s/"chain.csv")
    dst=d/"tracker/mav0"
    if a=="go":
        assert sha(bench.EXTERNAL/"external"/s/"config"/CONFIG)==PARAMS
        execute=bench.execute
        def joint(args,cwd,env,path,*rest):
            if args[0]==ORIGINAL:
                args[args.index("--threads")+1]="20"
                args+=["--refit","direct","--alignment","symmetric"]
                env=dict(env,OMP_NUM_THREADS="20")
            return execute(args,cwd,env,path,*rest)
        with patch.multiple(bench,FRONT=ORIGINAL,TRACKS={"raw":TRACK},STORE=STORE,execute=joint):
            q=bench.trial("raw",s,"go",j,order,nv,gpu)
        m=compare(dst/"gt_trajectory.csv",d/"goRun/gt_trajectory.csv-gs.csv")
        assert m["rows"]==int(header["writes"]) and max(m["max_m"],m["max_rad"])<1.e-6
    elif not final.exists():
        d.mkdir(parents=True,exist_ok=False)
        register=[track,"--input",bench.source_folder(s,4),"--out",d/"tracker",
                  "--stride","4","--method","orb","--features","512","--threads","20",
                  "--refit","direct","--alignment","symmetric"]
        args=command(dst,d/"return","joint",DETAIL_MODE if a=="v4" else 0)
        args[0]=exe
        if a=="v3":
            t=args.index("--detail")
            del args[t:t+2]
        args+=["--source-ready","pipe","--backend","warm"]
        env=dict(os.environ,OMP_NUM_THREADS="20",OMP_WAIT_POLICY="PASSIVE")
        before=resource.getrusage(resource.RUSAGE_CHILDREN)
        front,worker,overlap,elapsed,meter=pipeline.execute(register,args,env,d,True,nv,gpu)
        end=resource.getrusage(resource.RUSAGE_CHILDREN)
        own,others,other,rss=zip(*meter)
        row=json.loads((d/"stdout.log").read_text())
        assert row["parameters"]==42653202 and row["model"]==sha(weights("joint"))
        assert row["ray_hits"]>0 and row["messages"]==66 and row["packed"]==row["deferred"]==1
        if a=="v4":
            effective=verify_fine(s,dst/"fine.bin",row)
            if DETAIL_MODE==5:
                ref=json.loads((ROOT.parent/"guarded"/s/"guard.json").read_text())
                assert ref["fine_data"]==effective
                assert all(row[k]==ref[k] for k in ("sensor","camera","fine_birth","restricted","source","owner"))
                assert sha(exe)==ref["exe"]
        q=dict(mode="raw",scene=s,arm=a,rep=j,order=order,mapper=sha(exe),tracker=sha(track),params=row["model"],
               **{k:row[k] for k in ("map_id","sensor","camera","writes","points","output_bytes")},
               track=header["track"],log=sha(d/"stdout.log"),process_s=elapsed,track_s=front,map_s=worker-overlap,
               cpu_s=end.ru_utime+end.ru_stime-before.ru_utime-before.ru_stime,peak_mib=max(own)/2**20,
               rss_bytes=max(rss),other_peak_mib=max(other)/2**20,concurrent=int(max(others)>0),samples=len(own))
        atomic(final,q)
    else:
        q=json.loads(final.read_text())
        assert q["mapper"]==sha(exe)
    assert q["order"]==order and q["tracker"]==sha(track)
    assert sha(d/"tracker/registration.csv")==header["raw_path_sha"]
    assert q["map_id"]==sha(artifact(s,a,j)) and q["log"]==sha(d/"stdout.log")
    assert q["camera"]==sha(dst/"gt_trajectory.csv")==sha(incoming(s)/"gt_trajectory.csv")
    assert files(dst)[1]==header["sensor"]==q["sensor"] and q["writes"]==int(header["writes"])
    print("verified",s,a,j,q["process_s"],q["peak_mib"],q["concurrent"])
    return q


def measure():
    import pynvml as nv
    mutex=(ROOT/"clock.lock").open("a")
    fcntl.flock(mutex,fcntl.LOCK_EX|fcntl.LOCK_NB)
    nv.nvmlInit()
    try:
        gpu=nv.nvmlDeviceGetHandleByIndex(0)
        rows=[]
        for j in range(3):
            for i in range(4):
                s=TUM[(i+j)%4]
                for k in range(3):
                    a=ORDER[(k+j+i)%3]
                    rows.append(cold(s,a,j,len(rows),nv,gpu))
        assert len(rows)==36
        save("clock",rows)
    finally:
        nv.nvmlShutdown()
        mutex.close()


def score(s):
    from experiments.v4_read import evaluate
    times=[q for q in read(ROOT/"results/clock.csv") if q["scene"]==s]
    assert len(times)==9
    items=[(q["arm"]+q["rep"],artifact(s,q["arm"],int(q["rep"])),q["map_id"])for q in times]
    rows=evaluate(s,items,STORE/"scores"/s,"symmetric")
    for t,r in zip(times,rows,strict=True):
        r.update(rep=t["rep"],arm=t["arm"])
    save("timed_"+s,rows)


def queue():
    jobs={"measure":(set(),"v4_clock",["measure"],["results/clock.csv"])}
    for s in TUM:
        jobs[s]=({"measure"},"v4_clock",[s],["results/timed_"+s+".csv"])
    run("paired",jobs,4)


if __name__=="__main__":
    if len(sys.argv)==1:
        queue()
    elif sys.argv[1]=="measure":
        measure()
    else:
        score(sys.argv[1])
