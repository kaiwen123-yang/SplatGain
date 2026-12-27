"""Manifest-bound second public evidence release. No sensor, pose matrix, weights or private samples."""
import argparse
import csv
from hashlib import sha256
from io import StringIO
import json
import math
from pathlib import Path
import re
import zipfile

from experiments import field_evidence as first

TRI=[f"r{k}_{tag}" for k in (3,7) for tag in (
    "centers","center","center_outside","both_background","three_depth","three_shape","center_only")]
GEOMETRY=first.HEADER[:-4]+first.REGIONS+TRI
LINES="view post width_mm rows true_raster_mm depth_matched_mm hit_on_mm miss_on_mm near_side_mm far_side_mm miss_side_mm correct_side_mm hit_pct axis both_sides three".split()
FILM=GEOMETRY+first.AREAS+["channels","sse","ssim","lpips"]
ACTUAL=first.HEADER[:-4]+first.EXTRAS+first.REGIONS+TRI+["sse","channels","ssim","changed_half_mm","lpips"]
PHASE=first.HEADER[:-4]+first.EXTRAS+first.REGIONS+TRI+["channels","sse","ssim","lpips"]
SWEEP=first.HEADER[:-4]+first.REGIONS+TRI+first.EXTRAS+[
    "channels","sse","ssim","fore","fore_ok","back","back_ok","back_close","rows","resolvable","axis","sides","three","lpips"]
SCANNER={"bonn":8,"vista":12,"vista_new":6,"vista_b3":6,"office":6,"meeting":6}
PARTS=("object","ring","background","common_ref","common_sensor","unsupported","single","multiple","conflict")
ZONE=[zone+"_"+k for zone in PARTS for k in ("n","ok2","ok5","ok10","miss","close","fixed","lost")]
CHECK=GEOMETRY+ZONE+["ref_only_win","sensor_only_win","both_win","both_loss",
     "object_r3_count","object_r3_hits","object_r7_count","object_r7_hits","channels","sse","ssim","lpips"]
TAGS={"SplatGain-v3z-v3ae-numerical-views":"iros-review-20261226",
      "v3v-v3y-tum-per-view":"d57-evidence-20261226","v3l-v3u-tum-per-view":"d57-archive-20261224",
      "SplatGain-views-20261227-A":"iros-evidence-20261227-a"}


def entries(finished):
    def register(path,n,template,kind="matched",alias=None):
        block=first.read(path)
        assert len(block)==n, (path,len(block))
        for v in block:
            key=template.format(**v)
            if key.endswith("/"):
                key+="per_view.csv" if v["arm"]=="go" else "views.csv"
            if kind=="scanner":
                name=v["scene"]
                assert name in SCANNER
                group="scanner"
            elif kind=="changing":
                name="desk_changing_1"
                group="eth3d"
            elif kind=="sheets":
                name=v["test"]
                assert re.fullmatch("(still|clear|birth|move)_[01]",name)
                group="synthetic"
            elif kind=="sweep":
                name=v["scene"]
                assert re.fullmatch(r"w(0|8|17|31|53)_a(0|23|49|74|90)_t(0|26)_z(1250|2150)_(sensor|rough|jitter)",name)
                group="synthetic"
            else:
                name=v["scene"]
                assert name in first.TUM|first.ETH
                group="eth3d" if name in first.ETH else "tum"
            if alias:
                v=dict(v,_source_path=alias.format(**v))
            assert first.HASH.fullmatch(v["table"])
            yield key,group,name,v

    for m in ("fixed","raw"):
        for personal,label,count,where in (
            ("v3ap","interleaved",72,"native_clock/interleaved"),
            ("v3aq","clock/first",48,"decision_clock/first"),
            ("v3aw","paired",108,"inference/clock/paired")):
            yield from register(f"{personal}/{label}/{m}_scores",count,where+"/{mode}/r{rep}/{scene}/{arm}/")
        if finished:
            yield from register(f"v3ap/repeat/{m}_scores",72,"native_clock/repeat/{mode}/r{rep}/{scene}/{arm}/")
    yield from register("v3aq/scores",232,"integrated/{mode}/{scene}/{arm}/views.csv")
    yield from register("v3au/scores",264,"rays/maps/{scene}/{arm}/views.csv")
    yield from register("v3av/scores",72,"anchoring/build/{scene}/reads/{name}/{mapper}/views.csv",
            alias="anchoring/build/{scene}/reads/{source}/{mapper}/views.csv")
    yield from register("v3av/paired/scores",54,"anchoring/equal/{mode}/scores/{scene}/{arm}/views.csv")
    yield from register("v3ax/scores",360,"byte_limit/{condition}/{scene}/{arm}/views.csv",
            alias="byte_limit/{condition}/{scene}/{source}/views.csv")
    yield from register("v3ay/cases",81,"arrival/fields/{cut}/{arm}/views.csv","changing")
    yield from register("v3az/scores",168,"response/{scene}/{choice}_{seed}/{transform}/depth.csv")
    maps={(q["test"],q["arm"]):q for q in first.read("v3ba/maps")}
    proofs={(q["test"],q["arm"]):q for q in first.read("v3ba/readback")}
    assert set(maps)==set(proofs) and len(maps)==1560
    for row in first.read("v3ba/cases"):
        test,arm=row["test"],row["arm"]
        source=maps[test,arm]["copy_of"]
        assert maps[test,arm]["sha"]==maps[test,source]["sha"] and proofs[test,arm]["table"]==proofs[test,source]["table"]
        token,num=test.split("_")
        if token in ("sensor","known"):
            assert int(num) in (56,108,161,213,265,317,370,422)
            name,ds="desk_changing_1","eth3d"
        else:
            assert token in ("still","clear","birth","move") and num in ("0","1")
            name,ds=test,"synthetic"
        prefix=f"temporal/maps/{test}/"
        yield prefix+arm+"_views.csv",ds,name,dict(row,table=proofs[test,arm]["table"],
                                              _source_path=prefix+source+"_views.csv")
    yield from register("v3bb/cases",81,"bearing/fields/{cut}/{arm}/views.csv","changing")
    yield from register("v3bc/scores",300,"ordered/{condition}/{scene}/{arm}/views.csv")
    yield from register("v3be/simulation",144,"sheets/{mode}/{test}/{arm}_views.csv","sheets",
                alias="sheets/{mode}/{test}/{source}_views.csv")
    dimensions={(q["mode"],q["test"],q["arm"],q["width_mm"]):q for q in first.read("v3be/dimensions")}
    assert len(dimensions)==432
    for row in first.read("v3be/simulation"):
        t,m,a,s=[row[k] for k in ("test","mode","arm","source")]
        assert re.fullmatch("(still|clear|birth|move)_[01]",t)
        terms={w:dimensions[m,t,a,w] for w in ("12","23","42")}
        evidence={w+"_"+k:v for w,q in terms.items() for k,v in q.items()
                  if k in LINES[4:13]+["axis_pct","both_sides_pct","three_pct","lines"]}
        yield f"sheets/{m}/{t}/{a}_lines.csv","section",t,dict(evidence,table=row["ruler"],
                                              _source_path=f"sheets/{m}/{t}/{s}_lines.csv")
    if finished:
        yield from register("v3bd/scores",520,"forecast/delivery/{mode}/{scene}/{arm}/views.csv")
        yield from register("v3bf/scores",18,"actual_sheets/{mode}/{scene}/{system}/{arm}_views.csv",
            alias="actual_sheets/{mode}/{scene}/{system}/{source}_views.csv")
        yield from register("v3bg/cases",1512,"oblique/{scene}/{arm}_views.csv","sweep",
                            alias="oblique/{scene}/{source}_views.csv")
        for r in first.read("v3bj/scores"):
            prefix="surface_motion/{system}/{clock}/".format(**r)
            yield prefix+r["arm"]+"_views.csv","tum","1_room",dict(r,_source_path=prefix+r["source"]+"_views.csv")
        yield from register("v3bh/paired/raw_scores",108,"pipeline/clock/paired/{mode}/r{rep}/{scene}/{arm}/")
        yield from register("v3bk/scores",192,"landmark/{mode}/external/{scene}/{arm}/views.csv")
        yield from register("v3bl/scores",804,"surface_response/bound/{mode}/{scene}/{arm}/views.csv")
        transitions=first.read("v3bn/scores")
        assert len(transitions)==192
        for q in transitions:
            if q["mode"]!="raw":
                yield "reproject/{mode}/external/{scene}/{arm}/views.csv".format(**q),"tum",q["scene"],q
        yield from register("v3bq/scores",336,"phases/{mode}/{scene}/{system}/{arm}/views.csv")
        yield from register("v3bm/paired/raw_scores",144,"compressed/clock/paired/{mode}/r{rep}/{scene}/{arm}/")
        yield from register("v3br/scores",980,"relative/{mode}/{scene}/{arm}/views.csv")
        controls=first.read("v3bs/scores")
        assert len(controls)==192
        for q in controls:
            if q["mode"]!="raw":
                yield "symmetric/{mode}/external/{scene}/{arm}/views.csv".format(**q),"tum",q["scene"],q
        yield from register("v3aw/release/replay",2,"inference/downloads/{arm}.csv")
        yield from register("v3bu/scores",432,"fragments/{mode}/{scene}/{arm}/views.csv",
                            alias="fragments/{mode}/{scene}/{alias}/views.csv")
        yield from register("v3bv/scores",416,"liability/{mode}/{scene}/{arm}/views.csv",
                            alias="liability/{mode}/{scene}/{alias}/views.csv")
        yield from register("v3bm/repeat/raw_scores",144,"compressed/clock/repeat/{mode}/r{rep}/{scene}/{arm}/")
        for regime in ("direct","symmetric"):
            yield from register(f"v3bt/{regime}/raw_scores",120,"shared_front/clock/"+regime+"/{mode}/r{rep}/{scene}/{arm}/")
        yield from register("v3bx/scores",162,"scanner/{mode}/external/{scene}/{arm}/views.csv","scanner")


def dimensions(finished):
    return first.sizes()


def check_lines(rows):
    assert len(rows)==24
    numbers={}
    for i,t in enumerate(rows):
        assert (t["view"],t["post"],t["width_mm"],t["rows"])==(i//3,i%3,(12,23,42)[i%3],81)
        assert 0<=t["three"]<=min(t["axis"],t["both_sides"])<=81
        assert all(t[k].is_integer() for k in ("view","post","rows","width_mm","three","axis","both_sides"))
        assert all(0<=t[k]<=120.000001 for k in LINES if k.endswith("_mm"))
        assert abs(t["hit_pct"]-100.*t["hit_on_mm"]/t["true_raster_mm"])<1.e-8
        mass=sum(t[k] for k in ("true_raster_mm","correct_side_mm","miss_side_mm","far_side_mm","near_side_mm"))
        assert abs(mass-120.)<1.e-7
    for w in (12,23,42):
        subset=[t for t in rows if t["width_mm"]==w]
        for k in LINES[4:13]:
            numbers[f"{w}_{k}"]=math.fsum(t[k] for t in subset)/8.
        for k in ("axis","both_sides","three"):
            numbers[f"{w}_{k}_pct"]=100.*sum(t[k] for t in subset)/648.
        numbers[f"{w}_lines"]=sum(t["rows"] for t in subset)
    return dict(views=24,**numbers)


def validate(data,dataset,scene,dims):
    source=csv.reader(StringIO(data.decode("ascii")))
    names=next(source)
    if names in first.FORMATS:
        return first.validate(data,dataset,scene,dims)
    assert names in (GEOMETRY,LINES,FILM,SWEEP,ACTUAL,PHASE,CHECK) and len(set(names))==len(names),(scene,names)
    rows=[]
    for vals in source:
        assert len(vals)==len(names) and all(first.NUMBER.fullmatch(v) for v in vals)
        r=dict(zip(names,map(float,vals),strict=True))
        assert all(math.isfinite(v) for v in r.values())
        rows.append(r)
    if names==LINES:
        assert dataset=="section"
        return check_lines(rows)
    assert (names in (FILM,SWEEP))==(dataset=="synthetic")
    assert (names==CHECK)==(dataset=="scanner")
    last=-1
    for r in rows:
        assert all(v.is_integer() for k,v in r.items() if k not in ("ssim","lpips") and not k.endswith("_m"))
        assert r["index"]>last
        if dataset=="scanner":
            assert r["index"]%4==3
            for z in PARTS:
                assert 0<=r[z+"_ok2"]<=r[z+"_ok5"]<=r[z+"_ok10"]<=r[z+"_n"]<=r["valid"]
                assert r[z+"_ok10"]+r[z+"_miss"]+r[z+"_close"]<=r[z+"_n"]
            assert r["common_sensor_n"]==r["common_ref_n"]
        elif dataset=="tum":
            assert r["index"]%40==39
        else:
            assert dataset=="synthetic" and r["index"]==last+1.
        last=r["index"]
        assert r["valid"]>0 and r["hit"]+r["miss"]==r["valid"]==sum(r[k] for k in ("ok10","miss","close","distant"))
        assert r["valid"]<=640*480 and 0<=r["ok2"]<=r["ok10"]<=r["ok100"]<=r["hit"]
        assert 0<=r["edge2"]<=r["edge10"]<=r["edge"]<=r["valid"]
        for a in ("r3_","r7_"):
            assert r[a+"center"]+r[a+"center_outside"]==r[a+"ok10"]
            assert r[a+"three_shape"]<=r[a+"three_depth"]<=r[a+"center"]<=r[a+"ridge"]==r[a+"centers"]
        if names!=GEOMETRY:
            assert r["channels"]==3*640*480 and 0<=r["sse"]<=255**2*r["channels"]
        if "net" in r:
            assert r["net"]==r["gained"]-r["harmed"]
        if names==SWEEP:
            assert r["fore"]+r["back"]==r["valid"]
            assert 0<=r["three"]<=r["resolvable"]<=r["rows"]<=81
    if names==GEOMETRY:
        total=lambda k:sum(r[k] for r in rows)
        output=dict(views=len(rows),valid=total("valid"),ok10=total("ok10"))
        for k in ("ok10","ok2","edge10","close","miss"):
            output[k+"_pct"]=100.*total(k)/total("edge" if k=="edge10" else "valid")
        return output
    if names==SWEEP:
        assert len(rows)==6
    if names==FILM:
        assert len(rows)==8
    result=first.standard(rows)
    if names==CHECK:
        assert len(rows)==SCANNER[scene]
        for key in CHECK[len(GEOMETRY):-4]:
            result[key]=sum(r[key] for r in rows)
        for z in PARTS:
            for k in ("ok2","ok5","ok10","miss","close","fixed","lost"):
                key=z+"_"+k
                denom=result[z+"_n"]
                result[key+"_pct"]=100.*result[key]/denom if denom else None
        for k in ("object_r3","object_r7"):
            n=result[k+"_count"]
            result[k+"_pct"]=100.*result[k+"_hits"]/n if n else None
    for field in ("rows","resolvable","axis","sides","three","fore","fore_ok","back","back_ok",
                  "back_close","changed_half_mm","vacated_n","introduced_n","thin_n","background_n"):
        if field in names:
            result[field]=sum(r[field] for r in rows)
    return result


def inspect(*,finished,**kwargs):
    routes=list(entries(finished))
    count=sum([144,96,216,232,264,72,54,360,81,168,1560,81,300,144,144])
    if finished:
        count+=144+520+18+1512+112+108+192+804+168+336+144+980+168+2+432+416+144+240+162
    return first.inspect_registry(registry=routes,expected=count,dimensions=dimensions(finished),
                                  validator=validate,**kwargs)


def histories(inputs):
    h={}
    for path in inputs:
        tag=TAGS[path.stem]
        with zipfile.ZipFile(path) as z:
            assert z.testzip() is None
            for name in z.namelist():
                if name.endswith(".csv"):
                    item=z.read(name)
                    key=sha256(item).hexdigest()
                    if key not in h or tag!="iros-evidence-20261227-a":
                        h[key]=tag,item
    return h


if __name__=="__main__":
    assert __debug__
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--live",type=Path)
    parser.add_argument("--zip",type=Path)
    parser.add_argument("--prior-list",type=Path)
    parser.add_argument("--previous",action="append",default=[],type=Path)
    parser.add_argument("--output",type=Path)
    parser.add_argument("--initial-only",action="store_true")
    a=parser.parse_args()
    history=histories(a.previous)
    if a.prior_list:
        assert a.live and not history
        for line in a.prior_list.read_text("ascii").splitlines():
            h,tag=line.split()
            assert first.HASH.fullmatch(h) and re.fullmatch("[a-z0-9-]+",tag) and h not in history
            history[h]=tag,None
    if a.output:
        assert a.live and not a.zip and history and not a.initial_only
        info,data=inspect(finished=True,base=a.live,history=history,include=True)
        with a.output.open("xb") as f:
            f.write(data)
        print(json.dumps(info),len(data),sha256(data).hexdigest())
    else:
        print(json.dumps(inspect(finished=not a.initial_only,base=a.live,
              archive=a.zip.read_bytes() if a.zip else None,history=history)))
