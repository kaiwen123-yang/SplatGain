"""Screen the same write-only exposures with finite censored brackets."""
from pathlib import Path
import sys
import cv2
from experiments.v3bf_scan import PANEL,OUT,RUN,publish,digest,read,current,gather
from splatgain import v3bf_censored as censored
from splatgain.v3be_surface import cluster,recover,assign

ROOT=RUN/"gap_support"


def collect(mode,s):
    d=ROOT/mode/s
    d.mkdir(exist_ok=True,parents=True)
    if (d/"receipt.csv").exists():
        return
    frames,success,n=gather(mode,s,censored.extract)
    original=current(mode,s)
    rows=[]
    for k,items in frames.items():
        path=d/f"depth{k}.npz"
        censored.write(path,items)
        loaded=censored.load(path)
        assert len(items)==len(loaded)
        groups=cluster(loaded)
        use=[h for h in groups if len({q.frame for q in h})>=5]
        ready=[q for q in (recover(x) for x in use) if q is not None]
        fit=assign(original,ready)
        row=dict(mode=mode,scene=s,sampling=k,writes=n,frames_with_observations=success[k],
                 observations=len(items),groups=len(groups),multiview=len(use),accepted=len(ready),
                 edited_groups=len(fit),assigned=sum(len(q.indices) for q in fit),points=len(original),
                 signature=digest(path),code=digest(Path(censored.__file__)))
        rows.append(row)
        print(mode,s,k,len(items),len(groups),len(use),len(ready),len(fit),row["assigned"],flush=True)
    publish(d,"receipt",rows)


def verify():
    rows=[]
    for m,s in PANEL:
        d=ROOT/m/s
        records=read(d/"receipt.csv")
        for r in records:
            assert r["signature"]==digest(d/("depth"+r["sampling"]+".npz"))
            assert r["code"]==digest(Path(censored.__file__))
            rows.append({k:v for k,v in r.items() if k not in ("signature","code")})
    assert len(rows)==22
    old=read(OUT/"screen.csv")
    for x,y in zip(old,rows,strict=True):
        assert all(x[k]==y[k] for k in ("mode","scene","sampling","writes","points"))
    publish(OUT,"censored",rows)


if __name__=="__main__":
    assert __debug__
    cv2.setNumThreads(1)
    if sys.argv[1]=="verify":
        verify()
    else:
        collect(*sys.argv[1:])
