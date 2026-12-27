"""Change physical Gaussians via a fixed-order optical loss, then score with the unchanged reader."""
from hashlib import sha256
from pathlib import Path
import os
import sys
from statistics import mean
from unittest.mock import patch
import cv2
import numpy as np
from experiments import v3ax_score as eth
from experiments.v3ax_select import LOCK,inputs,save
from experiments.v3am_radiance import TRACKS,DEV,RUN,digest,publish,read,input_arrays
from experiments.v3ag_maps import score_one,queries
from splatgain.v3x_compact import unpack,DTYPE,HEADER
from splatgain.v3am_consensus import fit

SOURCE=Path(__file__).resolve()
ROOT=RUN/"ordered"
OUT=RUN/"results/v3bc"
LIB=ROOT/"native/liborder.so"
SCENES={"raw":DEV,"fixed":DEV,"anchored":LOCK,"learned":LOCK}
PANEL=tuple((k,s) for k,scenes in SCENES.items() for s in scenes)
MAIN="ordered"
OPTIONS=dict(steps=4,mask=3,curve=1,support=1.,front=.6,margin=.25,colour=12.,
             band=1.,radius=.8,coverage=.7,rate=.65)
TREATMENTS={"ordered":{},"drop_margin":dict(margin=0.),"drop_support":dict(support=0.),
        "drop_front":dict(front=0.),"drop_rgb":dict(colour=0.),"drop_curve":dict(curve=0),
        "frozen_width":dict(mask=1),"frozen_peak":dict(mask=2),"double":dict(band=2.),
        "front":dict(front=2.),"moment":dict(margin=1.),"short":dict(steps=2)}
ORDER=("base","colour","previous",*TREATMENTS)
UNIT=(0,1.,12.,1.,1.,1.,3)
PAINT=(2,2,.4)
COMPARE=eth.KEYS


def initial(mode,s):
    if mode in TRACKS:
        d=RUN/"native_clock/interleaved"/mode/"r0"/s/"compact"
        g=d/"field.sg16"
        r,=[a for a in read(RUN/f"results/v3ap/interleaved/{mode}_scores.csv")
            if a["arm"]=="compact" and a["scene"]==s and a["rep"]=="0"]
        assert digest(g)==r["map_id"]
        return g,input_arrays(TRACKS[mode],s,r),r
    row,path,_,z,rgb,T,K=inputs(mode,s)
    return path,(T,K,rgb,z),row


def update(original,adjusted,*,shape=True,peak=True):
    g=unpack(original)
    if (adjusted.shape!=g.shape or not np.array_equal(g[:,:7],adjusted[:,:7]) or
            not np.isfinite(adjusted).all() or np.any(adjusted[:,10:]<0.) or np.any(adjusted[:,10:]>1.)):
        raise ValueError("geometry identity lost")
    payload=bytearray(original[:-32])
    raw=np.frombuffer(payload,DTYPE,count=len(g),offset=HEADER.size)
    if shape:
        raw["s"]=adjusted[:,[7,9]]
    if peak:
        raw["alpha"]=np.rint(adjusted[:,10]*255.)
    raw["rgb"]=np.rint(adjusted[:,11:]*255.)
    blob=bytes(payload)+sha256(payload).digest()
    decoded=unpack(blob)
    assert np.array_equal(decoded[:,:7],g[:,:7])
    assert np.all(decoded[g[:,10]==0.,10]==0.)
    if not shape:
        assert np.array_equal(decoded[:,7:10],g[:,7:10])
    if not peak:
        assert np.array_equal(decoded[:,10],g[:,10])
    return blob


def transform(a,data,g,raw):
    if a=="base":
        return raw
    items=g.copy()
    items[:,9]=items[:,7]*.2
    if a=="colour":
        result=fit(LIB,items,*data,tint=4,consensus=PAINT)
    elif a=="previous":
        result=fit(LIB,items,*data,optical=(4,1.,12.,.65,1.,1.,3),consensus=PAINT)
    else:
        args=tuple({**OPTIONS,**TREATMENTS[a]}.values())
        result=fit(LIB,items,*data,optical=UNIT,ordered=args,consensus=PAINT)
    return update(raw,result,shape=a not in ("colour","frozen_width"),peak=a not in ("colour","frozen_peak"))


def build(key,s):
    location=ROOT/key/s
    parent,data,ref=initial(key,s)
    raw=parent.read_bytes()
    g=unpack(raw)
    T,K,rgb,z=data
    h=sha256(T.astype("<f8").tobytes()).hexdigest()
    rows=[]
    for arm in ORDER:
        target=location/arm/"field.sg16"
        target.parent.mkdir(exist_ok=True,parents=True)
        blob=transform(arm,data,g,raw)
        if arm=="base":
            if not target.exists():
                target.symlink_to(parent)
            assert target.samefile(parent)
        else:
            save(target,blob)
        q=unpack(blob)
        assert len(blob)==len(raw)
        rows.append(dict(condition=key,scene=s,arm=arm,source=arm,map_id=digest(target),
                    parent=digest(parent),sensor=ref["sensor"],track=ref["track"],poses=h,writes=len(T),
                    points=len(g),bytes=len(blob),library=digest(LIB),code=digest(SOURCE),
                    widths=int((g[:,7]!=q[:,7]).sum()),peaks=int((g[:,10]!=q[:,10]).sum()),
                    new_zeros=int(((g[:,10]>0.)&(q[:,10]==0.)).sum()),
                    colors=int((g[:,11:]!=q[:,11:]).any(1).sum())))
        print(key,s,arm,rows[-1]["peaks"],rows[-1]["widths"],flush=True)
    publish(location,"sealed",rows)


def panel():
    OUT.mkdir(exist_ok=True,parents=True)
    meta=[]
    for name,s in PANEL:
        d=ROOT/name/s
        rows=read(d/"sealed.csv")
        assert tuple(q["arm"] for q in rows)==ORDER
        assert all(len({q[k] for q in rows})==1 for k in
                   ("poses","parent","sensor","track","writes","points","bytes","library","code"))
        for r in rows:
            assert r["map_id"]==digest(d/r["arm"]/"field.sg16")
            assert r["library"]==digest(LIB) and r["code"]==digest(SOURCE)
        assert rows[0]["parent"]==rows[0]["map_id"]
        meta.extend(rows)
    assert len(meta)==15*20
    publish(OUT,"maps",meta)
    print(len(meta),"deliveries closed",flush=True)


def score(key,s):
    assert (OUT/"maps.csv").exists()
    if key not in TRACKS:
        with patch.multiple(eth,ROOT=ROOT,OUT=OUT,ORDER=ORDER,REFIT=()):
            return eth.score(key,s)
    import torch
    from experiments.v3x_export import query_list,metric
    torch.set_num_threads(1)
    torch.cuda.set_per_process_memory_fraction(.075)
    os.chdir(TRACKS[key])
    query_list.cache_clear()
    d=ROOT/key/s
    maps=read(d/"sealed.csv")
    assert [q["arm"] for q in maps]==list(ORDER)
    net,samples,baseline=metric(),queries(s),{}
    rows=[]
    with torch.inference_mode():
        for r in maps:
            src=d/r["arm"]
            assert digest(src/"field.sg16")==r["map_id"]
            v=score_one(s,src,net,samples,baseline)
            rows.append(dict(**r,**v))
    publish(d,"scores",rows)


def collect():
    panel()
    data=[]
    for key,s in PANEL:
        d=ROOT/key/s
        rows=read(d/"scores.csv")
        assert tuple(r["arm"] for r in rows)==ORDER
        clock=None
        for row in rows:
            file=d/row["arm"]/"views.csv"
            assert row["table"]==digest(file)
            assert row["map_id"]==digest(d/row["arm"]/"field.sg16")
            frame=[(x["index"],x["valid"],x["edge"]) for x in read(file)]
            if clock is None:
                clock=frame
            assert clock==frame
        base=rows[0]
        if key in TRACKS:
            control,=[a for a in read(RUN/f"results/v3ap/interleaved/{key}_scores.csv")
                if a["arm"]=="compact" and a["scene"]==s and a["rep"]=="0"]
        else:
            control,=[a for a in read(RUN/"results/v3av/paired/scores.csv")
                      if a["scene"]==s and a["arm"]==("au4" if key=="learned" else "shared_color")]
        assert base["sensor"]==control["sensor"]
        assert all(base[k]==rows[1][k]==control[k] for k in
                   ("views","valid","ok2_pct","ok10_pct","edge10_pct","miss_pct","close_pct"))
        assert abs(float(base["psnr"])-float(control["psnr"]))<1.e-8
        data.extend(rows)
    # The TUM reader additionally provides pixel transitions, the ETH3D reader does not.
    all_keys=list(dict.fromkeys(k for r in data for k in r))
    publish(OUT,"scores",[{k:r.get(k,"") for k in all_keys} for r in data])
    summary=[]
    for key,scenes in SCENES.items():
        for a in ORDER:
            block=[q for q in data if q["condition"]==key and q["arm"]==a]
            assert len(block)==len(scenes)
            r=dict(condition=key,arm=a,scenes=len(block),views=sum(int(q["views"]) for q in block))
            for metric in COMPARE:
                values=[float(q[metric]) for q in block if q[metric]]
                r[metric]=mean(values) if values else ""
                r[metric+"_n"]=len(values)
            summary.append(r)
    publish(OUT,"summary",summary)
    print("verified",len(data),sum(int(r["views"]) for r in data),flush=True)


if __name__=="__main__":
    assert __debug__
    cv2.setNumThreads(1)
    task,*args=sys.argv[1:]
    if task in ("collect","panel"):
        {"collect":collect,"panel":panel}[task]()
    else:
        assert tuple(args) in PANEL
        {"build":build,"score":score}[task](*args)
