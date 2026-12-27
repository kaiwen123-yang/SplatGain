"""Seal a patch of physical Gaussian slots. Keep the exact source bytes and field identities."""
from pathlib import Path
from hashlib import sha256
import sys
import time
import cv2
import numpy as np
from experiments.v3be_strips import ROOT,OUT,MODE,source,TRIALS,PANEL,RUN,read,publish,digest,unpack
from splatgain import v3be_surface as shape

SCENES=("1_desk","1_desk2","1_xyz","1_room")
ALL=tuple([(k,t) for k in MODE for t in PANEL]+[(k,t) for k in ("fixed","raw") for t in SCENES])
SYNTHETIC=tuple((k,t) for k in MODE for t in TRIALS)
ARMS=shape.STRATEGIES


def given(mode,name):
    if (mode,name) not in ALL:
        raise ValueError("unknown condition")
    if mode in MODE:
        return source(name,mode)
    from experiments.v3am_radiance import TRACKS,input_arrays
    d=RUN/"native_clock/interleaved"/mode/"r0"/name/"compact"
    p=d/"field.sg16"
    row,=[r for r in read(RUN/f"results/v3ap/interleaved/{mode}_scores.csv") if
          r["scene"]==name and r["arm"]=="compact" and r["rep"]=="0"]
    assert digest(p)==row["map_id"]
    T,K,rgb,depth=input_arrays(TRACKS[mode],name,row)
    return (depth.astype("d")/5000.,rgb.astype("f")/255.,K,T),p


def signature():
    files=(Path(__file__),Path(shape.__file__),Path(__file__).with_name("v3be_strips.py"))
    return sha256("".join(digest(p) for p in files).encode()).hexdigest()


def write(d,arm,ids,updated):
    if not ids.size:
        return ""
    f=d/(arm+".npz")
    with f.with_suffix(".part").open("wb") as stream:
        np.savez(stream,indices=ids.astype("<i4"),adjusted=updated[ids])
    f.with_suffix(".part").replace(f)
    return digest(f)


def decode(d,r):
    path=d/"source.sg16"
    assert digest(path)==r["parent"]
    g=unpack(path.read_bytes())
    if r["patch"]:
        f=d/(r["arm"]+".npz")
        assert digest(f)==r["patch"]
        with np.load(f,allow_pickle=False) as file:
            idx=file["indices"]
            assert int(r["slots"])==len(idx)==len(set(idx.tolist()))
            assert 0<=idx.min() and idx.max()<len(g)
            g[idx]=file["adjusted"]
    assert g.dtype==np.float32 and g.nbytes==int(r["float_bytes"])
    assert sha256(g.tobytes()).hexdigest()==r["field"]
    return g


def build(mode,name):
    d=ROOT/mode/name
    d.mkdir(exist_ok=True,parents=True)
    if (d/"maps.csv").exists():
        assert all(x["code"]==signature() for x in read(d/"maps.csv"))
        return
    start=time.monotonic()
    data,path=given(mode,name)
    incoming=d/"source.sg16"
    if not incoming.exists():
        incoming.symlink_to(path.resolve(strict=True))
    assert path.samefile(incoming)
    g=unpack(path.read_bytes())
    t=time.monotonic()
    sheets,obs,groups=shape.estimate(*data)
    candidates=shape.assign(g,sheets)
    duration=time.monotonic()-t
    idx=np.sort(np.concatenate([m.indices for m in candidates])) if candidates else np.array([],dtype=int)
    assert len(idx)==len(set(idx.tolist()))
    base=dict(mode=mode,test=name,writes=len(data[0]),observations=obs,groups=groups,
              estimates=len(sheets),accepted=len(candidates),slots=len(idx),points=len(g),
              parent=digest(path),code=signature(),float_bytes=g.nbytes,identify_s=duration)
    rows=[]
    records=[]
    for j,m in enumerate(candidates):
        a=m.sheet
        records.append(dict(mode=mode,test=name,group=j,views=a.views,slots=len(m.indices),samples=a.count,
             pitch_mm=1000.*a.pitch,width_mm=1000.*a.width,pixel_mm=1000.*a.point_width,
             length_mm=1000.*a.span,disagree_mm=1000.*a.contradiction,lanes=m.layout.columns,
             sigma_x_mm=m.layout.sigma_x*1000.,core=m.layout.min_core,side=m.layout.max_side))
    if records:
        publish(d,"estimates",records)
    seen={}
    for arm in ARMS:
        result=shape.edit(g,candidates,arm)
        changed=np.flatnonzero((result!=g).any(1))
        assert set(changed)<=set(idx)
        key=sha256(result.tobytes()).hexdigest()
        first=seen.setdefault(key,arm)
        patch=write(d,arm,idx,result) if arm!="prior" and arm==first else ""
        if first!=arm and first!="prior":
            q=d/(arm+".npz")
            if not q.exists():
                q.symlink_to(d/(first+".npz"))
            patch=digest(q)
        r=dict(**base,arm=arm,changed=len(changed),active=int((result[:,10]>0).sum()),
               field=key,patch=patch,first=first)
        assert np.array_equal(decode(d,{k:str(v) for k,v in r.items()}),result)
        rows.append(r)
    publish(d,"maps",rows)
    print(mode,name,obs,groups,len(sheets),len(candidates),len(idx),round(time.monotonic()-start,2),flush=True)


def panel():
    pool=[]
    sets=[]
    code=signature()
    for mode,name in ALL:
        d=ROOT/mode/name
        block=read(d/"maps.csv")
        assert tuple(r["arm"] for r in block)==ARMS and all(r["code"]==code for r in block)
        assert len({r["active"] for r in block if r["arm"]!="erase"})==1
        assert len({r["parent"] for r in block})==1
        for r in block:
            assert r["mode"]==mode and r["test"]==name
            decode(d,r)
        pool.extend(block)
        if int(block[0]["accepted"]):
            group=read(d/"estimates.csv")
            assert len(group)==int(block[0]["accepted"])
            sets+=group
    assert len(pool)==len(ALL)*len(ARMS)
    publish(OUT,"edits",pool)
    if sets:
        publish(OUT,"estimates",sets)
    print("verified",len(pool),"logical physical fields",len(sets),"estimated sheets",flush=True)


if __name__=="__main__":
    assert __debug__
    cv2.setNumThreads(1)
    if sys.argv[1]=="panel":
        panel()
    else:
        build(*sys.argv[1:])
