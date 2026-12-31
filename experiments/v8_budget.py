"""Matched raw TUM process batches. Keep isolated, overlapping and unknown clocks distinct."""
import json
import os
from pathlib import Path
import sys
import fcntl

from experiments import v7_cycle as cold
from experiments.v4_queue import ROOT, atomic, run, sha
from experiments.v7_service_clock import profile, TRACKER, SEED

V7 = Path(os.environ["SG_V7"])
OUT = ROOT/"budget"
RESULT = "budget"
TUM = cold.TUM
MODES = {"coarse": (160, 0, 4, "learned"), "short": (640, 24, 12, "expose"),
         "all": (640, 0, 0, "learned")}
ORDER = ("go", *MODES)
REPS = tuple(range(4))


def directory(j, name):
    return OUT/str(j)/name


def path(j, name, position, scene):
    d = directory(j, name)
    return cold.artifact(d/scene, "go") if name=="go" else d/f"{position:04d}/field.bin"


def request(j, name, order):
    from experiments.v3ad_sensor import source_folder
    if name == "go":
        return [sys.executable, "-B", "-m", "experiments.v8_budget", "external", str(j)]
    width, limit, cap, mode = MODES[name]
    base = ROOT/"refit/joint/11"
    meta = json.loads((base/"verified.json").read_text())
    assert meta["kind"]=="joint" and meta["step"]==480
    return [sys.executable,"-B","-m","splatgain.v8_stream","--input",
            *(source_folder(s,4) for s in order),"--destination", directory(j,name),
            "--native",V7/"stream_native","--weights",base/"model.pt","--sha256",meta["net"],
            "--kind","joint","--mode",mode,"--limit",str(limit),"--cap",str(cap),"--width",str(width)]


def verify(j, name, order, info, energy, *, checkpoint="refit/joint/11/model.pt",tracker=TRACKER,seed=SEED):
    from experiments.v4_sources import read
    from splatgain.v7_stream import checked_stream
    from experiments.v8_store import parts
    frozen = {t["scene"]:t for t in read(V7/"results/stream_serial.csv")}
    folder = directory(j,name)
    if name == "go":
        items = json.loads((folder/"time.json").read_text())
        assert [t["scene"] for t in items] == list(order)
        load = 0.
    else:
        report = json.loads((folder/"session.json").read_text())
        assert report["tracker"] == tracker and report["seed"] == seed
        assert report["model"] == (sha(ROOT/checkpoint) if checkpoint else "")
        items, load = report["records"], report["load_s"]
        width, limit, cap, mode = MODES[name]
        assert report["limit"] == limit and report["cap"] == cap and report["mode"] == mode
    rows = []
    for pos, (s,r) in enumerate(zip(order,items,strict=True)):
        f = path(j,name,pos,s)
        fixed = frozen[s]
        if name == "go":
            q = cold.review(folder/s, "go", s)
            assert q["map_id"] == sha(f)
            record = dict(width=160, detail=q["writes"], points=q["points"], camera=q["camera"],
                          writes=q["writes"], mapping_s=r["map_s"], initial_s=0., inputs_s=0.,
                          support_s=0., pairing_s=0., solver_s=0., correction_s=0., pack_s=0., groups=0)
        else:
            base = folder/f"{pos:04d}"
            data = base/"tracker/mav0"
            assert r["sensor"] == fixed["sensor"] == checked_stream(data/"coarse.bin",r["writes"])
            assert r["registration"] == fixed["registration"] == sha(base/"tracker/registration.csv")
            assert r["camera"] == sha(data/"gt_trajectory.csv")
            assert r["initial"] == sha(base/"seed.sg16") and r["field"] == sha(f)
            assert r["width"] == width and r["frames"] == r["writes"] == r["scheduled"]
            assert r["detail"] == (min(limit,r["frames"]) if limit else r["frames"])
            a,b = parts(f.read_bytes())
            assert len(a) == r["total_old"] and len(b) == r["total_new"]
            record = {k:r[k] for k in ("width","detail","camera","writes","mapping_s","initial_s",
                                      "inputs_s","support_s","pairing_s","solver_s","correction_s","pack_s","groups")}
            record["points"] = len(a)+len(b)
        assert record["camera"] == fixed["camera"] and record["writes"] == int(fixed["writes"])
        rows.append(dict(scene=s, rep=j, position=pos, arm=name, load_s=load, track_s=r["track_s"],
                         ready_s=r["ready_s"], size=f.stat().st_size, map_id=sha(f),
                         gpu_j=energy, **record, **info))
    assert sum(r["writes"] for r in rows) == 418
    return rows


def measure(rotation=None):
    import pynvml as nv
    from experiments.v3af_clock import PARAMS,CONFIG
    from experiments.v3x_clock import BINARY
    from experiments.v4_controls import save
    assert sha(Path(os.environ["GOENV"])/"equal/okvis2x_app_synchronous")==BINARY
    assert all(sha(cold.BASE/"gopanel/retain/external"/s/"config"/CONFIG)==PARAMS for s in TUM)
    assert sha(V7/"stream_native/track")==TRACKER and sha(V7/"stream_native/seed.so")==SEED
    OUT.mkdir(parents=True,exist_ok=True)
    entries = []
    nv.nvmlInit()
    try:
        device = nv.nvmlDeviceGetHandleByIndex(0)
        def sensor():
            try:
                return nv.nvmlDeviceGetTotalEnergyConsumption(device)
            except nv.NVMLError:
                return None
        for j in REPS:
            if rotation is None:
                order,sequence = TUM[j:]+TUM[:j],ORDER[j:]+ORDER[:j]
            else:
                order,sequence=rotation(j)
            assert sorted(order)==sorted(TUM) and sorted(sequence)==sorted(ORDER)
            for arm in sequence:
                folder = directory(j,arm)
                rec = folder/"verified.json"
                if rec.exists():
                    rows = json.loads(rec.read_text())
                    assert [v["scene"] for v in rows] == list(order)
                    assert all(sha(path(j,arm,i,s))==rows[i]["map_id"] for i,s in enumerate(order))
                else:
                    assert not folder.exists()
                    cmd = request(j,arm,order)
                    print("admit",j,arm,flush=True)
                    # Measure only once admitted. The process monitor also verifies no other GPU client.
                    import time
                    while any(q.pid != os.getpid() for q in nv.nvmlDeviceGetComputeRunningProcesses(device)):
                        time.sleep(5.)
                    before = sensor()
                    info = profile(cmd,OUT/f"{j}_{arm}.log",nv,device)
                    after = sensor()
                    energy = "" if before is None or after is None else (after-before)*.001
                    rows = verify(j,arm,order,info,energy)
                    atomic(rec,rows)
                print("checked",j,arm,rows[0]["process_s"],rows[0]["foreign"],rows[0]["unknown"],flush=True)
                entries += rows
    finally:
        nv.nvmlShutdown()
    save(RESULT,entries)


def score(s):
    import torch
    from experiments.v4_controls import save
    from experiments.v4_sources import read
    from experiments.v8_panel import maps, score as panel, validate
    from experiments.v8_store import init, parts, gpu
    init()
    from experiments.v3h_render import scene
    with torch.inference_mode():
        fields = [r for r in maps(s,False) if r[0] in ("compact","separate")]
        for row in read(ROOT/f"results/{RESULT}.csv"):
            if row["scene"] != s:
                continue
            a = row["arm"]
            f = path(int(row["rep"]),a,int(row["position"]),s)
            assert sha(f) == row["map_id"]
            cloud = scene(f) if a == "go" else tuple(gpu(v) for v in parts(f.read_bytes()))
            fields.append((a+"_"+row["rep"], cloud, "mix_rgb"))
        rows = panel(s,fields)
        assert len(rows) == len(ORDER)*len(REPS)+2
        validate(s,rows)
        save(RESULT+"_score_"+s,rows)


def launch():
    from experiments.v4_controls import save
    from experiments.v4_sources import read
    jobs = {"time": (set(),"v8_budget",["measure"],["results/budget.csv"])}
    jobs.update({s:({"time"},"v8_budget",["score",s],[f"results/budget_score_{s}.csv"]) for s in TUM})
    run("budget", jobs, 4)
    save("budget_score",[r for s in TUM for r in read(ROOT/f"results/budget_score_{s}.csv")])


if __name__ == "__main__":
    os.umask(0o077)
    if not sys.argv[1:]:
        launch()
    elif sys.argv[1] == "measure":
        with (ROOT/"log"/"meter.lock").open("a") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX|fcntl.LOCK_NB)
            measure()
    elif sys.argv[1] == "external":
        cold.OUT = OUT
        cold.worker("go", int(sys.argv[2]))
    elif sys.argv[1] == "score":
        score(sys.argv[2])
    else:
        raise ValueError("unknown stage")
