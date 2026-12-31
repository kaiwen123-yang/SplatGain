"""Build the smaller native working set, then compare geometry to an accepted full-buffer constructor."""
import json
import os
import sys
from pathlib import Path
import subprocess
import tempfile
import numpy as np

from experiments.v4_queue import ROOT,run,sha
from experiments.v4_sources import read,TUM
from experiments.v4_controls import save
from splatgain.v3x_compact import unpack
from splatgain.v7_stream import prep


NATIVE=ROOT/"compact_native"
OLD=ROOT/"complete/0/joint"
FILES=("track","seed.so","guard.so","adjoint.so","SHA256SUMS")


def verify():
    entries={v.split()[1]:v.split()[0]for v in (NATIVE/"SHA256SUMS").read_text().splitlines()}
    assert entries=={k:sha(NATIVE/k)for k in FILES[:-1]}
    return entries


def run_front(s):
    from experiments.v3ad_sensor import source_folder
    folder=ROOT/"compact_check"/s
    folder.mkdir(parents=True,exist_ok=False)
    with tempfile.TemporaryDirectory(dir=ROOT/"tmp")as scratch:
        dest=Path(scratch)/"fresh"
        src,info=prep(source_folder(s,4),dest,NATIVE,16)
        assert not (src/"fine.bin").exists()and not (src/"links.f64").exists()
        idx=TUM.index(s)
        reference=json.loads((OLD/"session.json").read_text())["records"][idx]
        assert all(reference[k]==info[k]for k in ("writes","scheduled","camera","sensor","registration"))
        a=OLD/f"{idx:04d}"/"seed.sg16"
        b=dest/"seed.sg16"
        assert sha(a)==reference["initial"] and sha(b)==info["initial"]
        (folder/"seed.sg16").write_bytes(b.read_bytes())
        assert sha(folder/"seed.sg16")==sha(b)
        x,y=unpack(a.read_bytes()),unpack(b.read_bytes())
        assert x.shape==y.shape and x.shape[1]==14 and np.isfinite(y).all()
        gap=np.abs(x-y)
        assert np.array_equal(x[:,:7],y[:,:7]) and gap[:,7:10].max()<.00025 and gap[:,10:].max()<1.01/255.
        return dict(scene=s,frames=info["writes"],points=len(x),file_bytes=b.stat().st_size,
                    xyz_changed=int((gap[:,:3]>0).any(1).sum()),rotation_changed=int((gap[:,3:7]>0).any(1).sum()),
                    shape_changed=int((gap[:,7:10]>0).any(1).sum()),opacity_changed=int((gap[:,10]>0).sum()),
                    color_changed=int((gap[:,11:]>0).any(1).sum()),max_shape=float(gap[:,7:10].max()),
                    max_code=int(round(255*float(gap[:,10:].max()))))


def validate():
    verify()
    rows=[]
    original=[json.loads(line)for line in (ROOT/"complete/0_joint.log").read_text().splitlines()
              if line.startswith('{"sensor"')]
    assert len(original)==4
    for s,prev in zip(TUM,original,strict=True):
        log=ROOT/"tmp"/("memory_"+s+".txt")
        with log.open("xb")as stream:
            subprocess.run([sys.executable,"-B","-m","experiments.v8_native","front",s],stdout=stream,check=True)
        info,rec=map(json.loads,log.read_text().splitlines())
        for k in ("writes","points","sensor","camera_csv","output_bytes","steps","consensus_steps","visibility_steps"):
            assert info[k]==prev[k]
        assert rec["scene"]==s and rec["points"]==info["points"]
        assert info["peak_allocated"]<prev["peak_allocated"]
        rows.append(dict(**rec,full_peak=prev["peak_allocated"],chunk_peak=info["peak_allocated"]))
    assert sum(r["frames"]for r in rows)==418
    save("native_seed",rows)


def queue():
    jobs={"compile":(set(),"v8_native",["compile"],["compact_native/"+f for f in FILES]),
          "verify":({"compile"},"v8_native",["verify"],["results/native_seed.csv"]+
                    [f"compact_check/{s}/seed.sg16"for s in TUM])}
    run("compact_seed",jobs,1)


if __name__=="__main__":
    os.umask(0o077)
    if not sys.argv[1:]:
        queue()
    elif sys.argv[1]=="compile":
        subprocess.run(["bash","experiments/v8_native_build.sh"],check=True)
        verify()
    elif sys.argv[1]=="verify":
        validate()
    elif sys.argv[1]=="front" and sys.argv[2]in TUM:
        print(json.dumps(run_front(sys.argv[2])),flush=True)
    else:
        raise ValueError("unsupported phase")
