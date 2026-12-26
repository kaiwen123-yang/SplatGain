"""Package only numerical public TUM/ETH3D readouts. Reuse earlier payloads by full digest."""
from argparse import ArgumentParser
from collections import Counter
from hashlib import sha256
from io import BytesIO,StringIO
from pathlib import Path
import csv
import math
import os
import re
import zipfile

from experiments.v3y_archive import HEADER

TUM = {"1_desk","1_desk2","1_xyz","1_room"}
ETH = {"cables_3","camera_shake_1","large_loop_1","planar_2","desk_changing_1",
       "mannequin_7","kidnap_1","einstein_1","plant_3"}
ETH_HEADER = [*HEADER[:-4],"channels","sse","ssim","lpips"]
SOURCES = {"events":468,"bench/spacing":72,"native":160,"persistent/maps":140,
           "rebut":108,"faster":104,"gopanel":38,"source/analytic":40}
HEX = re.compile("[0-9a-f]{64}")
NUMBER = re.compile(r"-?\d+(?:\.\d*)?(?:[Ee][+-]?\d+)?")


def validate(data,eth):
    rows = csv.reader(StringIO(data.decode("ascii")))
    fields = ETH_HEADER if eth else HEADER
    if next(rows,None)!=fields:
        raise ValueError("unexpected view schema")
    previous,count = -1,0
    for row in rows:
        if len(row)!=len(fields) or any(not NUMBER.fullmatch(v) or not math.isfinite(float(v)) for v in row):
            raise ValueError("invalid or missing numeric value")
        x = dict(zip(fields,map(float,row),strict=True))
        i = x["index"]
        if not (i.is_integer() and i>previous and i%(8 if eth else 40)==(4 if eth else 39)):
            raise ValueError("invalid evaluation time")
        if x["channels"]!=(739*458*3 if eth else 640*480*3):
            raise ValueError("unexpected evaluation dimensions")
        if not (x["hit"]+x["miss"]==x["valid"]==x["ok10"]+x["close"]+x["distant"]+x["miss"]
                and 0<=x["ok2"]<=x["ok5"]<=x["ok10"]<=x["hit"]
                and 0<=x["edge10"]<=x["edge"]<=x["valid"] and x["near"]+x["middle"]+x["far"]==x["valid"]):
            raise ValueError("view partition failed")
        previous,count = i,count+1
    if not count:
        raise ValueError("no view rows")
    return count


def candidates(base,key):
    root = base/key
    if root.resolve()!=root or not root.is_dir():
        raise ValueError("unexpected root")
    for sub in ("views.csv","per_view.csv"):
        for p in sorted(root.rglob(sub)):
            logical = p.relative_to(base)
            parts = set(logical.parts)
            if (p.resolve()!=p or not p.is_file() or len(parts&(ETH|TUM))!=1
                or not all(re.fullmatch("[A-Za-z0-9_]+",item) for item in logical.parts[:-1])):
                raise ValueError("unapproved table path")
            eth = bool(parts&ETH)
            if (key=="eth" and (not eth or "scores" not in parts)) or (eth and key not in ("eth","gopanel")):
                raise ValueError("wrong dataset")
            if key=="gopanel" and eth and "plant_3" not in parts:
                raise ValueError("wrong control")
            yield p,logical.as_posix(),eth


def pack(base,earlier,first,*,probe=False):
    known = {}
    for path,tag,total in ((earlier,"d57-archive-20261224",3003),(first,"d57-evidence-20261226",803)):
        digests = set(path.read_text("ascii").splitlines())
        assert len(digests)==total and not digests.intersection(known) and all(HEX.fullmatch(x) for x in digests)
        known.update({x:tag for x in digests})
    sections = dict(SOURCES)
    if not probe:
        with (base/"repo/results/eth/additional/scores.csv").open() as f:
            extra = list(csv.DictReader(f))
        assert len(extra)>=90 and {q["scene"] for q in extra}==ETH-{"cables_3","camera_shake_1","large_loop_1","planar_2"}
        sections["eth"] = 88+77+66+len(extra)
    else:
        sections["eth"] = None
    index = StringIO()
    writer = csv.writer(index,lineterminator="\n")
    writer.writerow(("logical","rows","bytes","sha256","source"))
    archive = {}
    counted = Counter()
    for key,total in sections.items():
        count = 0
        for p,logical,eth in candidates(base,key):
            data = p.read_bytes()
            n = validate(data,eth)
            h = sha256(data).hexdigest()
            if h in known:
                dest = known[h]
                counted["previous"]+=1
            else:
                dest = "tables/"+h+".csv"
                if dest in archive:
                    counted["internal_reuse"]+=1
                else:
                    archive[dest] = data
                    counted["unique"]+=1
                    counted["stored_rows"]+=n
            writer.writerow((logical,n,len(data),h,dest))
            counted["rows"]+=n
            counted["logical"]+=1
            counted["eth" if eth else "tum"]+=1
            count+=1
        assert total is None or count==total,(key,count,total)
    assert counted["previous"]+counted["unique"]+counted["internal_reuse"]==counted["logical"]
    archive["index.csv"] = index.getvalue().encode("ascii")
    archive["SHA256SUMS"] = "".join(sha256(archive[k]).hexdigest()+"  "+k+"\n" for k in sorted(archive)).encode()
    final = BytesIO()
    with zipfile.ZipFile(final,"w") as z:
        for k,data in sorted(archive.items()):
            meta = zipfile.ZipInfo(k,date_time=(2026,12,26,0,0,0))
            meta.external_attr = 0o100644<<16
            z.writestr(meta,data,compress_type=zipfile.ZIP_DEFLATED,compresslevel=9)
    raw = final.getvalue()
    with zipfile.ZipFile(BytesIO(raw)) as z:
        assert z.testzip() is None and all(z.read(k)==v for k,v in archive.items())
    print(dict(counted),len(raw),sha256(raw).hexdigest(),flush=True)
    return raw


if __name__=="__main__":
    p = ArgumentParser()
    p.add_argument("older_sha256s",type=Path)
    p.add_argument("prior_sha256s",type=Path)
    p.add_argument("--output",type=Path)
    p.add_argument("--probe",action="store_true")
    a = p.parse_args()
    if a.probe and a.output:
        p.error("a partial diagnostic cannot be exported")
    blob = pack(Path(os.environ["BASE"]).resolve(),a.older_sha256s,a.prior_sha256s,probe=a.probe)
    if a.output:
        with a.output.open("xb") as f:
            f.write(blob)
