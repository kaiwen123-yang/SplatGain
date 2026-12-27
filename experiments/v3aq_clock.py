"""Cold, complete RGB-D / camera-ready clocks for one frozen network seed.

Use the original native and external runner unchanged. Neural branches use
the same parent timer, tracker flags, sampler and per-map scoring pass.
"""
from contextlib import contextmanager
from hashlib import sha256
import json
import os
from pathlib import Path
import resource
import sys
from unittest.mock import patch

from experiments import v3ag_clock as bench
from experiments.v3ad_sensor import source_folder, digest, read, publish
from experiments.v3ap_clock import PROGRAM, METHODS, ROOT

ORDER = ("joint","go","plain","compact")
LEARNED = ("joint","plain")
SEED = 11
native = bench.trial


def code():
    src = Path(__file__).resolve().parent
    module = src.parent/"src/splatgain"
    paths = [src/(s+".py") for s in ("v3aq_delivery","v3aq_worker","v3ah_eval","v3ah_fit")]
    paths.extend(module/(s+".py") for s in ("v3aq_input","v3am_consensus","v3x_compact","v3ah_choices"))
    return sha256("".join(digest(f) for f in paths).encode()).hexdigest()


def registered(kind):
    record, = [q for q in read(ROOT/"results/v3ah/models.csv") if q["kind"]==kind and int(q["seed"])==SEED]
    model = ROOT/f"alternatives/fit/{kind}_{SEED}/checkpoint.pt"
    return model,record


def trial(mode,s,a,rep,rank,nv,gpu):
    if a not in LEARNED:
        return native(mode,s,a,rep,rank,nv,gpu)
    origin = bench.TRACKS[mode]
    src = origin/"external"/s
    raw = mode=="raw"
    ref, = read(src/"verified.csv")
    original = src/"mav0"
    folder = bench.STORE/mode/f"r{rep}"/s/a
    dest = folder/"done.json"
    model, saved = registered(a)
    sig = dict(mode=mode,scene=s,arm=a,rep=rep,order=rank,mapper=code(),
               tracker=digest(bench.FRONT) if raw else "",params=saved["final"])
    delivered = folder/"return"
    record = folder/"stdout.log"
    if dest.exists():
        q = json.loads(dest.read_text())
        assert all(q[k]==v for k,v in sig.items()) and q["log"]==digest(record)
        assert q["track"]==ref["track"] and q["map_id"]==digest(folder/"field.sg16")
        return q
    folder.mkdir(parents=True,exist_ok=True)
    incoming = folder/"tracker"/"mav0" if raw else original
    cmd = [sys.executable,"-Bu",os.environ["RENDER"],"experiments.v3aq_worker",
           "--input",incoming,"--out",delivered,"--policy",a,"--checkpoint",model]
    if raw:
        old, = read(src/"chain.csv")
        assert old["tracker"]==sig["tracker"] and old["track"]==ref["track"]
        track = [bench.FRONT,"--input",source_folder(s,4),"--out",incoming.parent,"--stride","4",
                 "--method","orb","--features","512","--threads","12"]
        tracking = dict(os.environ,OMP_NUM_THREADS="12",OMP_WAIT_POLICY="PASSIVE")
    env = os.environ.copy()
    usage0 = resource.getrusage(resource.RUSAGE_CHILDREN)
    start, front_s, meter = None,0.,[]
    if raw:
        start,end,meter = bench.execute(track,folder,tracking,folder/"front.log",nv,gpu)
        front_s = end-start
        for key in ("cam0","cam1"):
            (incoming/key).symlink_to("rgb0",target_is_directory=True)
    mid,stop,watch = bench.execute(cmd,folder,env,record,nv,gpu)
    usage = resource.getrusage(resource.RUSAGE_CHILDREN)
    elapsed = stop-(start if raw else mid)
    # Everything below verifies the returned bytes, without changing the delivered map.
    if raw:
        from experiments.v3ad_baseline import files
        info = json.loads((folder/"front.log").read_text())
        assert info["writes"]==info["scheduled"]==int(old["writes"])
        assert digest(incoming.parent/"registration.csv")==old["raw_path_sha"]
        for item in ("gt_trajectory.csv","rgb0/data.csv","depth0/data.csv"):
            assert digest(incoming/item) == digest(original/item)
        obs,h = files(incoming)
        assert len(obs)==info["writes"] and h==old["sensor"]==ref["sensor"]
    built = json.loads(record.read_text())
    assert built["kind"]==a and built["checkpoint"]==saved["final"]
    assert built["profile"]==[6,1,12,1,1.25,2,3] and built["color"]==[3,2,.4]
    assert built["camera"]==digest(incoming/"gt_trajectory.csv")
    assert built["sensor"]==ref["sensor"] and built["writes"]==int(ref["writes"])
    assert built["map_id"]==digest(delivered/"field.sg16")
    assert built["submitted"]==digest(delivered/"updated.npy") and built["applied"]==built["optical_cameras"]
    assert built["bytes"]==(delivered/"field.sg16").stat().st_size
    (folder/"field.sg16").symlink_to(Path("return")/"field.sg16")
    memory,contexts,other,rss = zip(*(meter+watch))
    assert max(memory)<2**40 and max(other)<2**40
    row = dict(**sig,**{k:built[k] for k in ("map_id","sensor","writes","points")},
               output_bytes=built["bytes"],camera=built["camera"],track=ref["track"],log=digest(record),
               process_s=elapsed,track_s=front_s,map_s=stop-mid,
               cpu_s=usage.ru_utime+usage.ru_stime-usage0.ru_utime-usage0.ru_stime,
               peak_mib=max(memory)/2**20,rss_bytes=max(rss),other_peak_mib=max(other)/2**20,
               concurrent=int(max(contexts)>0),samples=len(memory))
    stage = dest.with_suffix(".part")
    stage.write_text(json.dumps(row,allow_nan=False))
    stage.replace(dest)
    print(mode,s,a,rep,*[round(row[k],4) for k in ("track_s","map_s","process_s","other_peak_mib")],flush=True)
    return row


def validate(mode,rows):
    import numpy as np
    from splatgain.v3x_compact import unpack
    report = []
    for a in LEARNED:
        model, saved = registered(a)
        assert digest(model)==saved["checkpoint"]
        for q in rows:
            if q["arm"]!=a:
                continue
            p = bench.STORE/mode/("r"+q["rep"])/q["scene"]/a
            raw = json.loads((p/"stdout.log").read_text())
            assert q["mapper"]==code() and q["params"]==raw["checkpoint"]==saved["final"]
            assert raw["kind"]==a and raw["sensor"]==q["sensor"] and raw["camera"]==q["camera"]
            assert raw["map_id"]==q["map_id"]==digest(p/"field.sg16")
            assert raw["surface_solver"]==digest(ROOT/"consensus/native/libcolor.so")
            assert raw["kernel"]==digest(Path(os.environ["BASE"])/"source/libfactors.so")
            assert len(unpack((p/"field.sg16").read_bytes()))==int(q["points"])
            file = p/"return/updated.npy"
            assert file.stat().st_size==raw["pose_bytes"] and digest(file)==raw["submitted"]
            T = np.load(file,allow_pickle=False)
            assert T.shape==(int(q["writes"]),4,4) and np.isfinite(T).all()
            assert sha256(T.tobytes()).hexdigest()==raw["applied"]==raw["optical_cameras"]
            overhead = float(q["map_s"])-raw["prepared_s"]
            assert overhead>=0. and abs(sum(raw[k] for k in ("load_s","factor_s","decide_s","last_s"))
                                       -raw["prepared_s"])<1.e-6
            report.append(dict(scene=q["scene"],rep=q["rep"],arm=a,other_s=overhead,**raw))
    assert len(report)==sum(q["arm"] in LEARNED for q in rows)
    return report


@contextmanager
def clock(batch):
    if batch not in ("probe","first","repeat"):
        raise ValueError("unknown batch")
    with patch.multiple(bench, ORDER=ORDER,BIN=PROGRAM,RULES=METHODS,trial=trial,
                        OUT=ROOT/"results/v3aq/clock"/batch,STORE=ROOT/"decision_clock"/batch):
        yield


def pilot():
    import pynvml as nv
    nv.nvmlInit()
    try:
        with clock("probe"):
            rows = []
            for mode,method in (("raw","joint"),("fixed","plain")):
                q = trial(mode,"1_desk2",method,0,0,nv,nv.nvmlDeviceGetHandleByIndex(0))
                r = {k:str(v) for k,v in q.items()}
                rows.extend(validate(mode,[r]))
            print("validated preflight", len(rows), flush=True)
    finally:
        nv.nvmlShutdown()


if __name__=="__main__":
    assert __debug__
    if sys.argv[1]=="pilot":
        pilot()
    else:
        task,mode,batch = sys.argv[1:]
        assert mode in bench.TRACKS and batch in ("first","repeat")
        with clock(batch):
            if task=="run":
                bench.run(mode)
            else:
                assert task=="score"
                times = read(bench.OUT/f"{mode}_times.csv")
                extra = validate(mode,times)
                assert len(extra)==24
                publish(bench.OUT,mode+"_network",extra)
                bench.check(mode)
