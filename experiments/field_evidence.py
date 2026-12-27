"""Portable numerical evidence for the closed 2026-12-27 studies. No sensor data or camera arrays.

Enumerate only public TUM, ETH3D and synthetic *scores* with an explicit entry
in the repository. Recompute geometry, appearance and paired counts before
writing a content-addressed delta. No uncontrolled directory scan.
"""
from collections import Counter
import argparse
import csv
from hashlib import sha256
from io import BytesIO, StringIO
import math
from pathlib import Path
import re
import zipfile
from experiments.v3y_archive import HEADER

ROOT=Path(__file__).resolve().parents[1]/"results"
TUM={"1_desk","1_desk2","1_xyz","1_room"}
ETH={"sfm_lab_room_1","sfm_bench","plant_scene_2","sofa_shake","table_4","mannequin_face_1"}
FIELDS=["logical","dataset","scene","rows","bytes","sha256","source"]
SEGMENTS=("known","sensor")
EXTRAS="gained harmed net repaired_front lost_front newly_missing newly_seen new_front".split()
ORIGIN="original_front retained_front original_gap filled_gap originally_stable".split()
AREAS=[s+"_"+k for s in ("vacated","introduced","thin","background") for k in ("n","ok","miss","near")]
AREAS.insert(4,"ghost")
REGIONS=[f"r{r}_{k}" for r in (3,7) for k in
         "ridge side ok2 ok10 miss too_far predicted paired side_ok10 side_miss side_false".split()]
FORMATS=[HEADER]
for edge in (False,True):
    tri=[f"r{r}_{k}" for r in (3,7) for k in ("centers","center","center_outside","both_background",
         "three_depth","three_shape","center_only") if edge or k!="center_outside"]
    for before in ([],EXTRAS+ORIGIN,EXTRAS+AREAS+ORIGIN):
        FORMATS.append(HEADER[:-4]+before+REGIONS+tri+["channels","sse","ssim","lpips"])
NUMBER=re.compile(r"-?[0-9]+(?:\.[0-9]*)?(?:[eE][+-]?[0-9]+)?")
HASH=re.compile("[a-f0-9]{64}")


def read(path):
    with (ROOT/(path+".csv")).open(encoding="utf8") as f:
        return list(csv.DictReader(f))


def cases():
    def entry(key,n,pattern):
        rows=read(key)
        assert len(rows)==n
        for q in rows:
            s=q.get("scene","1_desk2")
            dataset="tum" if s in TUM else "eth3d"
            if "test" in q:
                a,b=q["test"].split("_")
                if a in SEGMENTS:
                    s="desk_changing_1"
                    assert int(b) in (56,108,161,213,265,317,370,422)
                    dataset="eth3d"
                else:
                    assert a in ("birth","move","clear","still") and b in ("0","1")
                    s=q["test"]
                    dataset="synthetic"
            if key.startswith("v3ar/"):
                s,dataset="desk_changing_1","eth3d"
            if dataset=="eth3d":
                assert s in ETH|{"desk_changing_1"}
            p=pattern.format(**q)
            if p.endswith("/"):
                p+="per_view.csv" if q["arm"]=="go" else "views.csv"
            if key=="v3aq/repeat_scores":
                if q["arm"]=="pilot":
                    p="integrated/preflight/joint/views.csv"
                if q["arm"]=="cold":
                    p="integrated/smokecold/views.csv"
            yield p,dataset,s,q

    yield from entry("v3af/clock_retain_per_field",60,"retain/r{round}/{scene}/{arm}/")
    yield from entry("v3ag/scores",80,"optical/{scene}/{arm}/views.csv")
    yield from entry("v3ag/envelope_scores",120,"envelope/{scene}/{arm}/views.csv")
    for m in ("fixed","raw"):
        yield from entry("v3ag/clock/"+m+"_scores",36,"coupled_clock/{mode}/r{rep}/{scene}/{arm}/")
    yield from entry("v3ag/transfer/scores",132,"eth_frozen/replay/{mode}/scores/{scene}/{arm}/views.csv")
    yield from entry("v3ah/scores",140,"alternatives/maps/{scene}/{arm}/views.csv")
    yield from entry("v3ak/scores",120,"camera/replay/{origin}/{scene}/{camera}/{mapper}/views.csv")
    yield from entry("v3am/scores",88,"consensus/{mode}/{scene}/{arm}/views.csv")
    for k,base,n in (("v3al","timecuts",192),("v3an","joint_extinction",264),("v3ao","relocal",264)):
        registry={(r["test"],r["arm"]):r for r in read(k+"/readback")}
        assert len(registry)==n
        for p,ds,s,q in entry(k+"/cases",n,base+"/{test}/{arm}_views.csv"):
            receipt=registry[q["test"],q["arm"]]
            assert int(receipt["valid_views"])==int(q["views"])
            yield p,ds,s,dict(q,table=receipt["table"])
    yield from entry("v3aq/repeat_scores",42,"integrated/repeated/{mode}/{scene}/{arm}/views.csv")
    yield from entry("v3ar/cases",72,"revisit_graph/fields/{cut}/{arm}/views.csv")
    yield from entry("v3aw/preflight_scores",3,"inference/parity/{arm}/views.csv")


def sizes():
    values={q["scene"]:3*int(q["height"])*int(q["width"]) for q in read("v3ag/transfer/tracks")}
    assert set(values)==ETH
    return dict(values,desk_changing_1=3*739*458)


def standard(rows):
    total=lambda k:sum(r[k] for r in rows)
    def percent(k,base="valid"):
        return 100.*total(k)/total(base) if total(base) else None
    data=dict(views=len(rows),valid=total("valid"),hits=total("hit"),mae_cm=percent("abs_m","hit"),
              capped_cm=percent("capped_m"),psnr=10.*math.log10(255.**2*total("channels")/total("sse")),
              ssim=total("ssim")/len(rows),lpips=total("lpips")/len(rows))
    for k in ("ok2","ok5","ok10","ok20","ok50","ok100","close","distant","miss"):
        data[k+"_pct"]=percent(k)
    for k in ("edge2","edge5","edge10"):
        data[k+"_pct"]=percent(k,"edge")
    if "net" in rows[0]:
        data.update({k:total(k) for k in EXTRAS})
    if "r3_ridge" in rows[0]:
        for i in (3,7):
            prefix=f"r{i}_"
            data[prefix+"count"]=total(prefix+"ridge")
            data[prefix+"flank_count"]=total(prefix+"side")
            for k in ("ok2","ok10","miss","too_far","three_shape","three_depth","center_only",
                      "both_background","side_ok10","side_miss","side_false"):
                data[prefix+k+"_pct"]=percent(prefix+k,prefix+("side" if k.startswith("side_") else "ridge"))
    return data


def validate(data,dataset,scene,dims):
    rows=csv.reader(StringIO(data.decode("ascii")))
    fields=next(rows)
    assert fields in FORMATS and len(set(fields))==len(fields),"unexpected schema"
    entries=[]
    previous=-1
    channels=dims[scene] if dataset=="eth3d" else 3*640*480
    for vals in rows:
        assert len(vals)==len(fields) and all(NUMBER.fullmatch(v) for v in vals)
        r=dict(zip(fields,map(float,vals),strict=True))
        assert all(math.isfinite(x) for x in r.values())
        assert all(v.is_integer() for k,v in r.items() if k not in ("ssim","lpips") and not k.endswith("_m"))
        i=r["index"]
        assert previous<i and i>=0 and r["channels"]==channels
        if dataset=="tum":
            assert i%40==39
        elif dataset=="eth3d":
            assert i%8==4
        else:
            assert dataset=="synthetic" and i==previous+1 and i<8
        assert r["valid"]>0 and r["hit"]+r["miss"]==r["valid"]==sum(r[k] for k in
                                                                    ("ok10","close","distant","miss"))
        assert 0<=r["ok2"]<=r["ok5"]<=r["ok10"]<=r["ok20"]<=r["ok50"]<=r["ok100"]<=r["hit"]
        assert 0<=r["edge2"]<=r["edge5"]<=r["edge10"]<=r["edge"]<=r["valid"]<=channels/3
        assert r["near"]+r["middle"]+r["far"]==r["valid"] and 0<=r["sse"]<=255**2*channels
        if "net" in r:
            assert r["net"]==r["gained"]-r["harmed"]
        if "r3_ok10" in r:
            for j in (3,7):
                k=f"r{j}_"
                assert r[k+"ridge"]==r[k+"centers"]>=r[k+"ok10"]>=r[k+"center"]
                assert r[k+"center"]+r.get(k+"center_outside",0)==r[k+"ok10"]
                assert 0<=r[k+"three_shape"]<=r[k+"three_depth"]<=r[k+"center"]
        previous=i
        entries.append(r)
    assert entries
    return standard(entries)


def inspect(base=None,*,archive=None,history=None,include=False):
    return inspect_registry(base=base,archive=archive,history=history,include=include,
                            registry=cases(),expected=1649,dimensions=sizes(),validator=validate)


def inspect_registry(*,registry,expected,dimensions,validator,base=None,archive=None,history=None,include=False):
    """Verify only explicitly registered public numerical tables. Aliases use the same content hash."""
    assert (base is None)!=(archive is None)
    supplied=archive is not None
    external=history or {}
    index={}
    if supplied:
        with zipfile.ZipFile(BytesIO(archive)) as z:
            assert z.testzip() is None and len(z.namelist())==len(set(z.namelist()))
            manifest={}
            for entry in z.read("SHA256SUMS").decode("ascii").splitlines():
                h,name=entry.split("  ")
                assert HASH.fullmatch(h) and name not in manifest
                manifest[name]=h
            assert set(manifest)==set(z.namelist())-{"SHA256SUMS"}
            stored={name:z.read(name) for name in manifest}
            assert all(h==sha256(stored[name]).hexdigest() for name,h in manifest.items())
            native=csv.DictReader(StringIO(stored.pop("index.csv").decode("ascii")))
            assert native.fieldnames==FIELDS
            for line in native:
                assert line["logical"] not in index
                index[line["logical"]]=line
    else:
        base=base.resolve()
        stored={}
    touched=set()
    rows=[]
    counts=Counter()
    known=set()
    dims=dimensions
    for logical,ds,scene,q in registry:
        assert re.fullmatch(r"[a-zA-Z0-9_]+(?:/[a-zA-Z0-9_]+)+\.csv",logical)
        assert logical not in known and not set(Path(logical).parts)&{"private","aperture","protected","COR"}
        known.add(logical)
        if supplied:
            reg=index[logical]
            h=reg["sha256"]
            assert HASH.fullmatch(h)
            uri=reg["source"]
            if uri.startswith("tables/"):
                data=stored[uri]
            else:
                assert h in external and external[h][0]==uri,"need the indicated previous public evidence"
                data=external[h][1]
        else:
            physical=q.get("_source_path",logical)
            assert re.fullmatch(r"[a-zA-Z0-9_]+(?:/[a-zA-Z0-9_]+)+\.csv",physical)
            assert not set(Path(physical).parts)&{"private","aperture","protected","COR"}
            assert physical.split("/")[0]==logical.split("/")[0]
            p=base/physical
            assert p.resolve()==p and p.is_file() and p.stat().st_size<3_000_000
            data=p.read_bytes()
            h=sha256(data).hexdigest()
            uri=external[h][0] if h in external else "tables/"+h+".csv"
        assert sha256(data).hexdigest()==h and h==q.get("table",h),(logical,"hash")
        summary=validator(data,ds,scene,dims)
        for key,value in summary.items():
            if key in q:
                if value is None:
                    assert not q[key]
                else:
                    assert math.isclose(float(q[key]),value,rel_tol=1.e-10,abs_tol=1.e-8),(logical,key,q[key],value)
                counts["checked_cells"]+=1
        row=dict(logical=logical,dataset=ds,scene=scene,rows=str(summary["views"]),
                 bytes=str(len(data)),sha256=h,source=uri)
        if supplied:
            assert row==reg
        if uri.startswith("tables/"):
            assert uri=="tables/"+h+".csv"
            if uri in touched:
                counts["shared"]+=1
            else:
                counts["unique"]+=1
                counts["unique_rows"]+=summary["views"]
                touched.add(uri)
                if not supplied and include:
                    stored[uri]=data
        else:
            counts["previous"]+=1
        counts[ds]+=1
        counts["logical"]+=1
        counts["rows"]+=summary["views"]
        rows.append(row)
    assert len(rows)==expected and counts["logical"]==counts["unique"]+counts["previous"]+counts["shared"]
    if supplied:
        assert known==set(index) and touched==set(stored)
        return dict(counts)
    if not include:
        return dict(counts)
    listing=StringIO()
    writer=csv.DictWriter(listing,FIELDS,lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
    stored["index.csv"]=listing.getvalue().encode("ascii")
    stored["SHA256SUMS"]="".join(sha256(stored[k]).hexdigest()+"  "+k+"\n" for k in sorted(stored)).encode("ascii")
    dest=BytesIO()
    with zipfile.ZipFile(dest,"w") as z:
        for name,data in sorted(stored.items()):
            member=zipfile.ZipInfo(name,(2026,12,27,0,0,0))
            member.external_attr=0o100644<<16
            z.writestr(member,data,compress_type=zipfile.ZIP_DEFLATED,compresslevel=9)
    result=dest.getvalue()
    with zipfile.ZipFile(BytesIO(result)) as z:
        assert z.testzip() is None and all(z.read(k)==v for k,v in stored.items())
    return dict(counts),result


if __name__=="__main__":
    assert __debug__
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--live",type=Path)
    p.add_argument("--zip",type=Path)
    p.add_argument("--previous",action="append",default=[],type=Path)
    p.add_argument("--prior-list",type=Path)
    p.add_argument("--output",type=Path)
    args=p.parse_args()
    history={}
    if args.prior_list:
        assert args.live
        for line in args.prior_list.read_text("ascii").splitlines():
            h,tag=line.split()
            assert HASH.fullmatch(h) and re.fullmatch("[a-z0-9-]+",tag) and h not in history
            history[h]=(tag,None)
    for prev in args.previous:
        tag={"SplatGain-v3z-v3ae-numerical-views":"iros-review-20261226",
             "v3v-v3y-tum-per-view":"d57-evidence-20261226",
             "v3l-v3u-tum-per-view":"d57-archive-20261224"}.get(prev.stem,prev.stem)
        with zipfile.ZipFile(prev) as z:
            assert z.testzip() is None
            for name in z.namelist():
                if name.endswith(".csv"):
                    b=z.read(name)
                    history.setdefault(sha256(b).hexdigest(),(tag,b))
    if args.output:
        assert args.live and history and not args.zip
        info,data=inspect(base=args.live,history=history,include=True)
        with args.output.open("xb") as f:
            f.write(data)
        print(info,len(data),sha256(data).hexdigest())
    else:
        print(inspect(base=args.live,archive=args.zip.read_bytes() if args.zip else None,history=history))
