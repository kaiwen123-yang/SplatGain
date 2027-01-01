"""Assemble a self-contained development review only from validated public counts."""
import argparse
import json
from pathlib import Path
from statistics import mean
from experiments.v10_audit import HOME,rows,values,validate,DEV,SEEDS,KINDS
from experiments.v10_verify import training,intervention,camera

TEMPLATE=Path(__file__).resolve().parents[1]/"docs/study/v10.html"
NAMES=("ok10","ok2","close","distant","miss","r3_hit","r7_hit","psnr","ssim","lpips")


def quantize(v):
    return [round(v[k],8) if k in v else None for k in NAMES]


def policies(lookup):
    for (s,b,r,a),v in lookup.items():
        yield [s,b,r,a,*quantize(values(v))]


def results(lookup):
    # Each option is compared to a real file with the same activation count or seed.
    def stats(s,b,r,arm):
        return values(lookup[s,b,r,arm])
    for s in DEV:
        for b in ("held","query"):
            for r in ("expected","band_ray"):
                ref=stats(s,b,r,"base")
                for tag in ("analytic",*KINDS,"mute","reverse","fixed","wrong","equal","no_adjust"):
                    names=[tag] if tag=="analytic" else [f"{tag}_{i}" for i in SEEDS]
                    sample=[stats(s,b,r,n) for n in names]
                    yield [s,b,r,tag,*quantize({k:mean(x[k]for x in sample)-ref[k] for k in NAMES if k in ref})]


def draw():
    training()
    intervention()
    camera()
    data={}
    for j in ("A","B","C","D","CD","Read"):
        if j=="CD":
            # The supplementary trial is separately checked by intervention().
            cd=rows(HOME/"CD_quality.csv")
            data[j]=[[v["scene"],v["subset"],v["reader"],v["arm"],*quantize(values(v))]for v in cd]
        else:
            q=validate(j,rows(HOME/f"{j}_quality.csv"))
            data[j]=list(policies(q))
            if j=="Read":
                data["effects"]=list(results(q))
    from experiments.v10_final import verify_rear,verify_bounds
    from experiments.v10_guard_check import datasets
    q=verify_rear()
    data["Rear"]=list(policies(q))
    data["limits"]=[{k:(v if k in ("scene","reader") else int(v))for k,v in row.items()}
                    for row in verify_bounds()]
    data["returns"]=[[s,m,a,int(v["locked_to_good"]),int(v["near_to_good"]),int(v["harm"]),
                      int(v["gain"]),int(v["near_to_miss"])]for (s,_,m,a),v in q.items()]
    guard,prior,_=datasets()
    entries=[]
    for s in DEV:
        for m in ("expected","band_ray"):
            key=s,"query",m
            for policy in ("joint","plain","analytic"):
                names=[policy] if policy=="analytic" else [f"{policy}_{n}"for n in SEEDS]
                for label,suffix in (("base",""),("full",""),("guard","_guard"),("shuffle","_shuffle")):
                    items=[values((guard if suffix else prior)[(*key,"base" if label=="base" else n+suffix)]) for n in names]
                    entries.append([s,policy,m,label,*quantize({k:mean(x[k]for x in items)for k in NAMES})])
    data["veto"]=entries
    pose=rows(HOME/"Pose_cross.csv")
    data["pose"]=[[v["scene"],v["subset"],v["pose"],v["reader"],v["arm"],
                   int(v["ok2"]),int(v["valid"])]for v in pose]
    data["fit"]=[{k:float(r[k]) if k!="kind" else r[k]for k in ("kind","seed","step","loss","check")}
                 for n in SEEDS for r in rows(HOME/f"E{n}_history.csv")]
    doc=TEMPLATE.read_text(encoding="utf8")
    assert doc.count("__EVIDENCE__")==1
    return doc.replace("__EVIDENCE__",json.dumps(data,separators=(",",":"),allow_nan=False)).encode()


if __name__=="__main__":
    if not __debug__:
        raise RuntimeError("enable assertions")
    p=argparse.ArgumentParser()
    p.add_argument("--check",action="store_true")
    check=p.parse_args().check
    f=HOME/"index.html"
    raw=draw()
    if check:
        assert f.read_bytes()==raw
    else:
        f.write_bytes(raw)
    print("verified",len(raw))
