"""Recover the original admission camera for every delivered slot, never the query camera."""
from pathlib import Path
from tempfile import TemporaryDirectory
import numpy as np
from experiments.v3aw_clock import command,check_output,HOME as NATIVE
from experiments.v3bf_activate import TRACKS,read,digest,publish,unpack,RUN
from splatgain.v3ba_scene import ownership
from experiments.v3am_radiance import input_arrays
import json
import subprocess

ROOT=RUN/"surface_motion"
OUT=RUN/"results/v3bj"
S="1_room"
PRIOR=NATIVE/"clock/paired/raw/r0"/S
PARENTS=("compact","au4")


def capture():
    path=TRACKS["raw"]/"external"/S/"mav0"
    t,_,_,z=input_arrays(TRACKS["raw"],S,json.loads((PRIOR/"compact/done.json").read_text()))
    tiles=ownership(z.astype("d")/5000.)
    compact=unpack((PRIOR/"compact/field.sg16").read_bytes())
    assert len(tiles)==len(compact)
    ROOT.mkdir(exist_ok=True,parents=True)
    OUT.mkdir(exist_ok=True,parents=True)
    stored=json.loads((PRIOR/"au4/stdout.log").read_text())
    with TemporaryDirectory(dir=ROOT,prefix="identity.") as tmp:
        home=Path(tmp)
        args=command("au4",path,home/"return")+["--trace","yes"]
        data=json.loads(subprocess.check_output(args))
        ref,=read(path.parent/"verified.csv")
        check_output("au4",data,home,ref,path)
        for k in ("owner","source","model","camera","sensor","old","points","writes","stride"):
            assert data[k]==stored[k]
        ids=home/"return/owner.bin"
        sensor=home/"return/pixels.bin"
        assert digest(ids)==data["owner"] and digest(sensor)==data["source"]
        owner=np.fromfile(ids,"<i4")
        pixel=np.fromfile(sensor,"<i4")
    n=len(tiles)
    assert data["old"]==n and len(owner)==len(pixel)==data["points"]
    assert np.array_equal(owner[:n],tiles*2)
    assert (owner[n:]%2==1).all()
    assert np.array_equal(pixel//19200,owner//384)
    assert np.array_equal(owner%384//2,(pixel%19200//160//10)*16+(pixel%160//10))
    assert stored["writes"]==len(t)==169
    records=[]
    for arm,rows in (("compact",owner[:n]),("au4",owner)):
        p=ROOT/(arm+"_address.npy")
        np.save(p,rows,allow_pickle=False)
        records.append(dict(system=arm,source=digest(PRIOR/arm/"field.sg16"),points=len(rows),old=n,
                evidence=stored["owner"],observations=stored["source"],address=digest(p)))
    publish(OUT,"identity",records)
    print("matched",n,len(owner),len(t),flush=True)


if __name__=="__main__":
    assert __debug__
    capture()
