"""Secondary byte-cap control: stop when further marginal increments become negative."""
from hashlib import sha256
import sys
import numpy as np
import cv2
from experiments.v3ax_select import (ROOT,OUT,SOURCES,LOCK,read,publish,digest,inputs,probes,unpack,projected,
                                      solver,select_bytes,save)


def stage(key,s):
    root=ROOT/key/s
    rows=read(root/"chosen.csv")
    values=[]
    for name in ("aware","wide_aware"):
        r,=[q for q in rows if q["arm"]==name]
        target=name+"_stop"
        prefix=int(r["K"])-int(r["negative"] or 0)
        assert prefix>0
        before=root/name/"field.sg16"
        assert r["map_id"]==digest(before)
        path=root/target/"field.sg16"
        if prefix==int(r["K"]):
            path.parent.mkdir(exist_ok=True)
            if not path.exists():
                path.symlink_to(before)
            assert path.samefile(before)
        else:
            _,p,_,z,rgb,T,K=inputs(key,s)
            raw=p.read_bytes()
            active=np.flatnonzero(unpack(raw)[:,10]>0.)
            scale=float(r["scale"])
            g=unpack(select_bytes(raw,active,scale=scale))
            d=z.astype("f")/5000.
            locations,w=probes(d.astype("d"))
            weight=np.zeros_like(d,dtype="d")
            weight.reshape(len(d),-1)[locations>=0]=w
            ids,_,_,_,forced=projected(solver,g,T,K,d,weight,int(r["K"]),workers=2)[2]
            assert len(ids)-forced==prefix
            assert sha256(select_bytes(raw,active[ids],scale=scale)).hexdigest()==r["map_id"]
            save(path,select_bytes(raw,active[ids[:prefix]],scale=scale))
        assert path.stat().st_size==prefix*16+72
        values.append(dict(condition=key,scene=s,arm=target,parent=name,points=prefix,bytes=path.stat().st_size,
                           removed=int(r["K"])-prefix,map_id=digest(path)))
    publish(root,"stop",values)


def panel():
    rows=[]
    for key in SOURCES:
        for s in LOCK:
            group=read(ROOT/key/s/"stop.csv")
            for r in group:
                assert r["map_id"]==digest(ROOT/key/s/r["arm"]/"field.sg16")
            rows.extend(group)
    assert len(rows)==48
    publish(OUT,"stop",rows)
    print("rechecked",len(rows),sum(int(q["removed"])>0 for q in rows),flush=True)


if __name__=="__main__":
    assert __debug__
    cv2.setNumThreads(1)
    if sys.argv[1]=="panel":
        panel()
    else:
        for key in SOURCES:
            stage(key,sys.argv[1])
