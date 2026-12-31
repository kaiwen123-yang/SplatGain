"""Exact frame extraction for the published review. Decode the authorized local render only."""
import argparse
from hashlib import sha256
from itertools import product
import os
from pathlib import Path
from statistics import mean
from experiments.v9_check import HERE,table,index,emit
from experiments.v9_movie_check import verify
from experiments.v9_office_input_check import IDS,SENSORS

PICKS=(26,7,9,10)
NAMES=tuple((j,str(n),m)for j,n in zip(IDS,PICKS,strict=True)for m in SENSORS)


def split():
    readings=index(table(HERE/"office_read.csv"),"path sensor width arm reader")
    views=table(HERE/"movie_views.csv")
    for m,a in product(SENSORS,("go","mass")):
        data=[]
        for j in IDS:
            arr=[v for v in views if v["sensor"]==m and v["path"]==j]
            ref=readings[j,m,"640",a,"band_ray"]
            n=sum(int(t["valid"])for t in arr)
            assert n==int(ref["valid"])
            near=sum(int(t[a+"_near2"])for t in arr)
            far=sum(int(t[a+"_far2"])for t in arr)
            record=dict(ok2=int(ref["ok2"]),near2=near,far2=far,near10=int(ref["close"]),
                        far10=int(ref["distant"]),miss=int(ref["miss"]),ok10=int(ref["ok10"]))
            record.update(near_band=near-record["near10"],far_band=far-record["far10"])
            assert record["near_band"]+record["far_band"]==record["ok10"]-record["ok2"]
            assert record["ok2"]+near+far+record["miss"]==n
            data.append({k:100*x/n for k,x in record.items()})
            yield dict(sensor=m,arm=a,path=j,**data[-1])
        yield dict(sensor=m,arm=a,path="all",**{k:mean(r[k]for r in data)for k in data[0]})


def timeline():
    t=index([v for v in table(HERE/"movie_order.csv")if v["kind"]=="view"],"path position sensor")
    v=index(table(HERE/"movie_views.csv"),"path position sensor")
    for key in NAMES:
        line=t[key]
        row=v[key]
        name="office_"+"_".join(key)+".jpg"
        yield dict(path=key[0],position=key[1],sensor=key[2],frame=int(line["first"])+4,
                   seconds=int(line["first"])/12.,file=name,
                   **{a+"_"+k:100*int(row[a+"_"+k])/int(row["valid"])for a,k in
                      product(("go","mass"),("ok2","ok10","near2","far2"))})


def render():
    import cv2
    from experiments.v4_controls import save
    cv2.setNumThreads(1)
    root=Path(os.environ["SG_RUN"])
    meta,=table(HERE/"movie.csv")
    movie=root/"release"/meta["name"]
    assert sha256(movie.read_bytes()).hexdigest()==meta["sha256"]
    dest=root/"v9/movie"
    dest.mkdir(exist_ok=False,parents=True)
    rows=list(timeline())
    lookup={v["frame"]:v for v in rows}
    reader=cv2.VideoCapture(str(movie))
    for j in range(int(meta["frames"])):
        ok,frame=reader.read()
        assert ok
        if j in lookup:
            v=lookup[j]
            ok,arr=cv2.imencode(".jpg",frame,[cv2.IMWRITE_JPEG_QUALITY,94])
            assert ok and frame.shape==(1080,1920,3)
            payload=arr.tobytes()
            with (dest/v["file"]).open("xb")as f:
                f.write(payload)
            v.update(bytes=len(payload),sha256=sha256(payload).hexdigest())
    reader.release()
    assert len(rows)==8 and all(v["bytes"]>5000 for v in rows)
    save("v9_movie_panels",rows)


def audit():
    verify()
    meta,=table(HERE/"movie.csv")
    ack,=table(HERE/"movie_receipt.csv")
    assert ack["file"]==meta["name"]and ack["bytes"]==meta["bytes"]and ack["sha256"]==meta["sha256"]
    for first,r in zip(timeline(),table(HERE/"movie_panels.csv"),strict=True):
        assert all(str(v)==r[k]for k,v in first.items())
        path=HERE/"frames"/r["file"]
        payload=path.read_bytes()
        assert payload[:2]==b"\xff\xd8"and payload[-2:]==b"\xff\xd9"
        assert int(r["bytes"])==len(payload)and sha256(payload).hexdigest()==r["sha256"]


if __name__=="__main__":
    if not __debug__:
        raise RuntimeError("enable assertions")
    p=argparse.ArgumentParser()
    a=p.add_mutually_exclusive_group()
    a.add_argument("--check",action="store_true")
    a.add_argument("--render",action="store_true")
    a.add_argument("--queue",action="store_true")
    opt=p.parse_args()
    if opt.render:
        render()
    elif opt.queue:
        from experiments.v4_queue import ROOT,run
        assert (ROOT/"receipts/v9_office_movie.exit").read_text().strip()=="0"
        run("v9_movie_panels",{"images":(set(),"v9_movie_panels",["--render"],
          ["v9/movie/"+r["file"]for r in timeline()]+["results/v9_movie_panels.csv"])},1)
    else:
        audit()
        emit("movie_bias",split(),opt.check)
