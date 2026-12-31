"""Clock the complete raw RGB-D to map path, charging for every pose and colour adjustment."""
from contextlib import contextmanager
import fcntl
import json
import os
import sys
from unittest.mock import patch

from experiments import v8_budget as raw,v8_context_clock as parent
from experiments.v4_queue import ROOT,sha,run
from experiments.v4_controls import save
from experiments.v4_sources import read,TUM
from experiments.v8_deployment import monitor

RESULT="v9_clock"
OUT=ROOT/RESULT
LIB=ROOT/"v9/native/motion.so"
REPS=tuple(range(8))
ORDER=("go","profile","original","ahead","quick","image","balanced")
CHANNELS={k:3 for k in ORDER[1:]}
MODES={k:(160,16,8,"directional")for k in CHANNELS}
STRENGTH={k:1. for k in CHANNELS}
LOOKAHEAD=("ahead","balanced","image")
STEPS={"profile":6,"ahead":6,"quick":3,"image":6,"balanced":4}
PERM=(ORDER,("quick","image","profile","go","balanced","original","ahead"),
      ("balanced","original","ahead","go","profile","quick","image"),
      ("image","quick","original","balanced","profile","go","ahead"))


def rotation(j):
    i=j%4
    return TUM[i:]+TUM[:i],PERM[i]if j<4 else PERM[i][::-1]


def request(j,name,order):
    if name=="go":
        return [sys.executable,"-B","-m","experiments.v9_clock","external",str(j)]
    cmd=parent.request(j,name,order)
    cmd.append("--prefetch"if name in LOOKAHEAD else"--compact")
    if name in STEPS:
        cmd.extend(["--motion","profile"if name=="ahead"else name,"--motion-module",LIB,
                    "--motion-sha256",sha(LIB),"--motion-threads","5"])
    return cmd


def validate_adjusted(folder,item,mode):
    import numpy as np
    from splatgain.v7_stream import checked_stream
    from splatgain.v8_deploy import observations
    from splatgain.v9_native_motion import timebase
    src=folder/"tracker/mav0"
    out=folder/"revised/mav0"
    assert item["adjusted_sensor"]==checked_stream(out/"coarse.bin",item["writes"])
    assert item["adjusted_camera"]==sha(out/"gt_trajectory.csv")!=item["camera"]
    assert item["original_rgb"]==sha(out/"rgb.npy")
    assert item["policy"]==("profile"if mode=="ahead"else mode)
    prev,c,d=observations(src)
    current,new,z=observations(out)
    M,records=timebase(src,prev)
    rgb=np.load(out/"rgb.npy",allow_pickle=False)
    assert np.array_equal(d,z)and np.array_equal(prev[0],rgb[0])and np.allclose(current,rgb@M,atol=1.e-9,rtol=0.)
    assert all((src/x/"data.csv").read_bytes()==(out/x/"data.csv").read_bytes()for x in ("rgb0","depth0"))
    assert len(records)==len(d)==item["writes"]
    assert (new!=c).any()and np.array_equal(new[(z<1500)|(z>40000)],c[(z<1500)|(z>40000)])
    history=json.loads((out/"residuals.json").read_text())
    assert item["updates"]==len(history)==STEPS[mode]
    assert max(x["residual"]for x in history)==item["worst_motion"]<1.e-6
    assert all(x["photo"]>0 and (x["geo"]==0)==(mode=="image")for x in history)
    assert 0.<item["equations_s"]<=item["motion_s"]<=item["initial_s"]


def inspect(j,name,order,info,energy):
    rows=parent.verify(j,name,order,info,energy)
    for v in rows:
        v.update(lookahead=int(name in LOOKAHEAD),updates=0,motion_s=0.,equations_s=0.,worst_motion=0.,
                 adjusted_camera=v["camera"],adjusted_sensor="")
    if name!="go":
        folder=raw.directory(j,name)
        obj=json.loads((folder/"session.json").read_text())
        assert obj["prefetch"]==int(name in LOOKAHEAD)and obj["sparse"]
        if name in STEPS:
            assert obj["motion_module"]==sha(LIB)and obj["motion_threads"]==5
            for i,(r,it)in enumerate(zip(rows,obj["records"],strict=True)):
                validate_adjusted(folder/f"{i:04d}",it,name)
                r.update({k:it[k]for k in ("updates","motion_s","equations_s","worst_motion",
                                           "adjusted_camera","adjusted_sensor")})
        else:
            assert "motion_mode"not in obj and name=="original"
    return rows


def queue():
    for g in ("v9_native","v9_partition_maps","v9_partition_export"):
        assert (ROOT/f"receipts/{g}.exit").read_text().strip()=="0"
    rec=json.loads((ROOT/"receipts/v9_native_native.json").read_text())
    assert sha(LIB)==rec["outputs"]["v9/native/motion.so"]
    assert not OUT.exists()
    for j in REPS:
        a=rotation(j)[1]
        assert sorted(a)==sorted(ORDER)and abs(a.index("profile")-a.index("go"))==1
    jobs={"time":(set(),"v9_clock",["measure"],[f"results/{RESULT}.csv"])}
    for s in TUM:
        jobs[s]=({"time"},"v9_clock",["score",s],[f"results/{RESULT}_score_{s}.csv"])
    run("v9_clock",jobs,4)
    save(RESULT+"_score",[r for s in TUM for r in read(ROOT/f"results/{RESULT}_score_{s}.csv")])


@contextmanager
def configured(destination=OUT):
    with patch.multiple(parent,OUT=destination,ORDER=ORDER,CHANNELS=CHANNELS,STRENGTH=STRENGTH),patch.multiple(
            raw,OUT=destination,ORDER=ORDER,MODES=MODES,REPS=REPS,RESULT=RESULT,request=request,profile=monitor):
        yield


if __name__=="__main__":
    os.umask(0o077)
    with configured():
        if len(sys.argv)==1:
            queue()
        elif sys.argv[1]=="measure":
            verifier=raw.verify
            def dispatch(*args):
                with patch.object(raw,"verify",verifier):
                    return inspect(*args)
            with patch.object(raw,"verify",dispatch),(ROOT/"log/meter.lock").open("a")as lock:
                fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
                raw.measure(rotation=rotation)
        elif sys.argv[1]=="external":
            j=int(sys.argv[2])
            raw.cold.OUT=OUT
            if j>=4:
                raw.cold.TUM=rotation(j)[0]
            raw.cold.worker("go",j)
        elif sys.argv[1]=="score":
            parent.score(sys.argv[2],RESULT)
        else:
            raise ValueError("unexpected timing command")
