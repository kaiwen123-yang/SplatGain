"""Re-use the raw ORB correspondence graph. Only the refinement loss changes."""
from pathlib import Path
from tempfile import TemporaryDirectory
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from unittest.mock import patch
import json
import os
import sys
import time
import subprocess
import cv2
import numpy as np
from scipy.spatial.transform import Rotation
from experiments import v3bk_maps as system
from experiments.v3ad_sensor import check,read,publish,digest,source_folder,DEV
from experiments.v3bk_tracks import PRIOR
from experiments.v3bk_fit import where as existing

ROOT=Path(os.environ["SG_RUN"])/"reproject"
BIN=ROOT/"native/sgtrack"
OUT=ROOT.parent/"results/v3bn"
MODES=("raw","ray4","ray1","ray8","direct","short","all","crisp")
PANEL=tuple((s,m) for s in DEV for m in MODES)
EXPECTED="9f8fb74c96ecd65cfca2178a0f55f7ab47192cc0c3e127efa27baf2047abda9d"


def where(s,m):
    assert (s,m) in PANEL
    if m=="raw":
        return existing(s,m)
    return ROOT/m/"external"/s


def fit(s,m,*,method=None,alignment=None):
    source=PRIOR/"external"/s
    ref,=read(source/"chain.csv")
    origin=source/"mav0"
    receipt=ROOT/m/"records"
    receipt.mkdir(exist_ok=True,parents=True)
    if (receipt/(s+".csv")).exists():
        return
    assert digest(BIN)==EXPECTED
    name=method if method is not None else (m if m!="raw" else "same")
    with TemporaryDirectory(dir=ROOT) as tmp:
        q=Path(tmp)/"chain"
        args=[BIN,"--input",source_folder(s,4),"--out",q,"--stride","4","--features","512",
              "--method","orb","--threads","6","--refit",name]
        if alignment is not None:
            args+=["--alignment",alignment]
        t=time.monotonic()
        p=json.loads(subprocess.check_output(args,env=dict(os.environ,OMP_NUM_THREADS="6",OMP_WAIT_POLICY="PASSIVE")))
        elapsed=time.monotonic()-t
        assert p["refit"]==name
        if alignment is not None:
            assert p["alignment"]==alignment and 0<=p["adjusted"]<=p["matches"]
        for key in ("pairs","sampled","located","writes","scheduled","tested","connected","long_edges"):
            assert int(p[key])==int(ref[key]),(s,m,key,p[key],ref[key])
        assert p["sampled"]==p["located"] and p["writes"]==p["scheduled"]
        records=read(q/"registration.csv")
        assert [(r["index"],r["features"]) for r in records]==[(r["index"],r["features"]) for r in read(source/"registration.csv")]
        _,valid=check(q,s,dict(**p,stride=4,sensor=ref["sensor"]))
        active=where(s,m)
        if m=="raw":
            assert digest(q/"registration.csv")==ref["raw_path_sha"]
            assert digest(q/"mav0/gt_trajectory.csv")==digest(origin/"gt_trajectory.csv")
            reg,=read(active/"verified.csv")
        else:
            d=active/"mav0"
            d.mkdir(exist_ok=True,parents=True)
            for k in ("rgb0","depth0","cam0","cam1"):
                target=origin/("rgb0" if k.startswith("cam") else k)
                if not (d/k).exists():
                    (d/k).symlink_to(target,target_is_directory=True)
                assert (d/k).samefile(target)
            for k in ("rgb0/data.csv","depth0/data.csv"):
                assert digest(d/k)==digest(q/"mav0"/k)
            path=d/"gt_trajectory.csv"
            path.write_bytes((q/"mav0/gt_trajectory.csv").read_bytes())
            ids=np.array(list(valid))
            T=np.stack(list(valid.values()))
            assert np.array_equal(ids,np.arange(0,p["pairs"],4))
            np.savez(active/"full.npz",ids=ids,T=T)
            reg=dict(track=digest(active/"full.npz"),camera=digest(path),sensor=ref["sensor"],writes=p["writes"])
            publish(active,"verified",[reg])
            publish(active,"ready",[dict(scene=s,mode=m,**reg)])
        row=dict(scene=s,mode=m,tracker=digest(BIN),registration=digest(q/"registration.csv"),wall_s=elapsed,
                 **p,**{k:reg[k] for k in ("sensor","camera","track")})
        assert row["camera"]==digest(active/"mav0/gt_trajectory.csv") and row["track"]==digest(active/"full.npz")
        publish(receipt,s,[row])
        print(s,m,p["steps"],round(elapsed,4),round(p["optimize_s"],4),flush=True)


def register():
    with ThreadPoolExecutor(max_workers=3) as pool:
        tasks=[pool.submit(fit,s,m) for m in MODES for s in reversed(DEV)]
        for q in tasks:
            q.result()
    records=[]
    for s,m in PANEL:
        r,=read(ROOT/m/"records"/(s+".csv"))
        assert r["tracker"]==digest(BIN) and r["camera"]==digest(where(s,m)/"mav0/gt_trajectory.csv")
        assert r["track"]==digest(where(s,m)/"full.npz")
        records.append(r)
    assert len(records)==32
    assert all(sum(int(x["writes"]) for x in records if x["mode"]==m)==418 for m in MODES)
    publish(OUT,"tracks",records)


@contextmanager
def scope():
    with patch.multiple(system,PANEL=PANEL,MODES=MODES,ROOT=ROOT,OUT=OUT,where=where):
        yield


def run(task,*args):
    with scope():
        if task in ("seal","poses","collect"):
            getattr(system,task)()
        else:
            s,m=args
            assert (s,m) in PANEL and m!="raw"
            if task=="score":
                system.score(s,m)
            else:
                assert task in ("outside","native")
                system.build(s,m,task)


if __name__=="__main__":
    assert __debug__
    cv2.setNumThreads(1)
    command,*args=sys.argv[1:]
    if command=="register":
        register()
    else:
        run(command,*args)
