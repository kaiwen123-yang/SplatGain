"""Match public movie frame tallies to terminal camera and geometry records."""
from pathlib import Path
import csv
from hashlib import sha256
import json
import math

HOME=Path(__file__).resolve().parents[1]/"results"
KEYS=(("raw",81),("fixed",81),("message",81),("synthetic",8))


def read(p):
    with p.open(encoding="utf8") as f:
        return list(csv.DictReader(f))


def audit(root=HOME):
    d=root/"reel"
    movie,=read(d/"verification.csv")
    path=d/"timeline.csv"
    assert sha256(path.read_bytes()).hexdigest()==movie["timeline"]
    scenes=read(path)
    starts={}
    position=0
    for row in scenes:
        assert position==int(row["start"]) and int(row["length"])>0
        starts.setdefault(row["section"],position)
        position+=int(row["length"])
    assert position==int(movie["decoded"])==3758
    assert len(scenes)==int(movie["panels"])==264
    assert (movie["width"],movie["height"],movie["rate"])==("1920","1080","15")
    assert float(movie["min_encoding_psnr"])>23.
    answer={}
    for domain,size in KEYS:
        rows=read(d/(domain+".csv"))
        marks=[s for s in scenes if s["section"]==domain]
        assert len(marks)==len(rows)==size
        if domain=="synthetic":
            extra=[s for s in scenes if s["section"]=="sheets"]
            assert len(extra)==8
            assert all(a["views_sha"]==b["capture"] for a,b in zip(extra,rows,strict=True))
        pairs=tuple(k[:-5] for k in rows[0] if k.endswith("_ok10"))
        left,right={"message":("blank_29","joint_29"),"synthetic":("union","checked_repair")}.get(domain,("go","au4"))
        for r,film in zip(rows,marks,strict=True):
            assert r["capture"]==film["views_sha"] and r["domain"]==domain
            assert all(r[k]==film[k] for k in ("index","scene","valid","gained","harmed","net"))
            for a in pairs:
                assert sum(int(r[a+"_"+k]) for k in ("ok10","miss","close","distant"))==int(r["valid"])
            assert int(r[right+"_ok10"])-int(r[left+"_ok10"])==int(r["net"])
            assert int(r["gained"])-int(r["harmed"])==int(r["net"])
        if domain in ("raw","fixed","message"):
            base=read(root/("v3ah/scores.csv" if domain=="message" else f"v3aw/paired/{domain}_scores.csv"))
            for scene in sorted(set(q["scene"] for q in rows)):
                area=[r for r in rows if r["scene"]==scene]
                for a in pairs:
                    r,=[q for q in base if q["scene"]==scene and q["arm"]==a and q.get("rep","0")=="0"]
                    assert all(q[a+"_table"]==r["table"] and q[a+"_field"]==r.get("map_id",r.get("key")) for q in area)
                    den=sum(int(q["valid"]) for q in area)
                    assert den==int(r["valid"]) and len(area)==int(r["views"])
                    for k in ("ok10","miss","close"):
                        v=100.*sum(int(q[a+"_"+k]) for q in area)/den
                        assert abs(v-float(r[k+"_pct"]))<1.e-8
                    err=sum(int(q[a+"_sse"]) for q in area)
                    psnr=10.*math.log10(255.**2*640*480*3*len(area)/err)
                    assert abs(psnr-float(r["psnr"]))<1.e-8
        key=lambda r:int(r["net"])
        result=lambda v:{k:v[k] for k in ("scene","index","net","gained","harmed")}
        answer[domain]=dict(views=len(rows),wins=sum(key(q)>0 for q in rows),
                   losses=sum(key(q)<0 for q in rows),net=sum(map(key,rows)),
                   highest=result(max(rows,key=key)),lowest=result(min(rows,key=key)))
    return dict(start_frames=starts,sections=answer,frames=position,duration_s=position/15.)


if __name__=="__main__":
    assert __debug__
    print(json.dumps(audit(),indent=2,allow_nan=False))
