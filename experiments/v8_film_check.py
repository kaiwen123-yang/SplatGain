"""Rebuild the complete edit list and reconcile it to both frozen-geometry reports."""
import argparse
import hashlib
from pathlib import Path
from experiments.v8_check import HERE,table,index
from experiments.v8_cost_check import TUM

KEYS=("expected","band_ray")
COUNTS=(14,15,19,33)


def check(path=None):
    record,=table(HERE/"film.csv")
    if path is not None:
        assert path.stat().st_size==int(record["bytes"])
        with path.open("rb") as f:
            assert hashlib.file_digest(f,"sha256").hexdigest()==record["sha256"]
    slides=table(HERE/"film_timeline.csv")
    views=index(table(HERE/"film_views.csv"),"scene position method")
    assert len(views)==162 and len(slides)==104
    depth=index(table(HERE/"depth_modes.csv"),"scene field method")
    origin=index(table(HERE/"deployment_score.csv"),"scene arm")
    cursor=0
    sequence=iter(slides)
    def compare(frames,kind,scene="",method="",number=0):
        nonlocal cursor
        item=next(sequence)
        assert [item[k]for k in ("first","end","kind","scene","method","position")]==[
            str(cursor),str(cursor+frames),kind,scene,method,str(number)]
        cursor+=frames
    compare(60,"intro")
    for s,n in zip(TUM,COUNTS,strict=True):
        compare(36,"section",s)
        for i in range(1,n+1):
            compare(9,"sequence",s,"expected",i)
        def benefit(i):
            r=views[s,str(i),"expected"]
            return (int(r["fixed"])-int(r["broken"]))/int(r["valid"])
        for kind,fn in (("maximum",max),("minimum",min)):
            i=fn(range(1,n+1),key=benefit)
            for m in KEYS:
                compare(30,kind,s,m,i)
        for m in KEYS:
            rows=[views[s,str(i),m]for i in range(1,n+1)]
            for v in rows:
                assert int(v["fixed"])-int(v["broken"])==int(v["odds_ok10"])-int(v["go_ok10"])
            for a in ("go","odds"):
                base=depth[s,a+"_0",m]
                for k in ("ok10","close","distant","miss"):
                    assert sum(int(v[a+"_"+k])for v in rows)==int(base[k])
                assert sum(int(v[a+"_sse"])for v in rows)==int(origin[s,a+"_0"]["sse"])
                assert sum(int(v["valid"])for v in rows)==int(base["valid"])
                assert all(sum(int(v[a+"_"+k])for k in ("ok10","close","distant","miss"))==int(v["valid"])for v in rows)
    compare(60,"summary")
    compare(72,"credit")
    assert not list(sequence)and cursor==int(record["frames"])==1545
    assert cursor/int(record["fps"])==float(record["seconds"])
    plates=table(HERE/"matched_plates.csv")
    assert [v["position"]for v in plates]==["15","4"]
    for plate in plates:
        row=views["1_desk2",plate["position"],"expected"]
        assert all(plate[k]==v for k,v in row.items())
        image=(HERE/"figures"/plate["file"]).read_bytes()
        assert hashlib.sha256(image).hexdigest()==plate["sha256"]
        assert int.from_bytes(image[16:20],"big")==1308 and int.from_bytes(image[20:24],"big")==654
    for k in KEYS:
        wins=sum(int(v["fixed"])>int(v["broken"])for (_,_,m),v in views.items()if m==k)
        print(k,wins,"of",sum(COUNTS))
    print("timeline",len(slides),cursor,record["sha256"])


if __name__=="__main__":
    if not __debug__:
        raise RuntimeError("enable assertions")
    parser=argparse.ArgumentParser()
    parser.add_argument("--file",type=Path)
    check(parser.parse_args().file)
