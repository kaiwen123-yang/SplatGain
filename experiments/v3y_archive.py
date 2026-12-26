"""Build a deterministic numerical-only delta from the public TUM score directories."""
from argparse import ArgumentParser
from collections import Counter
import csv
from hashlib import sha256
from io import StringIO, BytesIO
import math
import os
from pathlib import Path
import re
import zipfile

HEADER = ("index,valid,hit,common,edge,abs_m,common_abs_m,close,distant,miss,severe,capped_m,"
          "ok2,ok5,ok10,ok20,ok50,ok100,edge2,edge5,edge10,near,near_ok10,near_hit,near_abs_m,"
          "middle,middle_ok10,middle_hit,middle_abs_m,far,far_ok10,far_hit,far_abs_m,exclusive10,"
          "sse,channels,ssim,lpips").split(",")
SCENES = {"1_desk","1_desk2","1_xyz","1_room","2_xyz","2_desk","3_long_office_household",
          "3_cabinet","2_pioneer_slam3"}
SECTIONS = {"run":133,"smooth":21,"aligned":21,"wide":376,"transfer":6,"recovered":6,
            "dense_fit":30,"delivery":98,"influence":84}
PREVIOUS = "d57-archive-20261224"


def check(data):
    rows = csv.reader(StringIO(data.decode("ascii")))
    if next(rows)!=HEADER:
        raise ValueError("unexpected CSV schema")
    last = -1
    count = 0
    for row in rows:
        if len(row)!=len(HEADER) or any(not re.fullmatch(r"-?\d+(?:\.\d*)?(?:[Ee][+-]?\d+)?",x)
                                      or not math.isfinite(float(x)) for x in row):
            raise ValueError("non-numeric value")
        q = dict(zip(HEADER,map(float,row),strict=True))
        if not (q["index"].is_integer() and q["index"]>last and q["index"]%40==39 and
                q["hit"]+q["miss"]==q["valid"] and q["ok2"]<=q["ok5"]<=q["ok10"]<=q["hit"] and
                q["channels"]==640*480*3):
            raise ValueError("bad denominator or order")
        last = q["index"]
        count += 1
    if not count:
        raise ValueError("empty table")
    return count


def package(base,prior,with_second):
    known = set(prior.read_text("ascii").splitlines())
    assert len(known)==3003 and all(re.fullmatch("[0-9a-f]{64}",x) for x in known)
    sections = {**SECTIONS,"bench":120 if with_second else 60}
    archive = {}
    index = StringIO()
    writer = csv.writer(index,lineterminator="\n")
    writer.writerow(("logical","rows","bytes","sha256","source"))
    covered = Counter()
    for section,expected in sections.items():
        folder = base/section
        paths = []
        for name in ("per_view.csv","views.csv"):
            for p in folder.rglob(name):
                k = p.relative_to(base)
                if section=="bench" and k.parts[1] not in (("shared","separate") if with_second else ("shared",)):
                    continue
                if not (p.resolve()==p and p.is_file() and len(SCENES.intersection(k.parts))==1 and
                       all(re.fullmatch("[a-z0-9_]+",x) for x in k.parts[:-1])):
                    raise ValueError("unexpected file source")
                paths.append(p)
        assert len(paths)==expected,(section,len(paths),expected)
        for p in sorted(paths):
            raw = p.read_bytes()
            n = check(raw)
            digest = sha256(raw).hexdigest()
            if digest in known:
                source = PREVIOUS
                covered["prior"] += 1
            else:
                source = "tables/"+digest+".csv"
                if source not in archive:
                    archive[source] = raw
                    covered["new_rows"] += n
                    covered["files"] += 1
                else:
                    covered["duplicate"] += 1
            writer.writerow((p.relative_to(base).as_posix(),n,len(raw),digest,source))
            covered["rows"] += n
            covered["logical"] += 1
    assert covered["files"]+covered["prior"]+covered["duplicate"]==covered["logical"]
    archive["index.csv"] = index.getvalue().encode("ascii")
    archive["SHA256SUMS"] = "".join(sha256(archive[k]).hexdigest()+"  "+k+"\n" for k in sorted(archive)).encode()
    stream = BytesIO()
    with zipfile.ZipFile(stream,"w") as z:
        for k in sorted(archive):
            meta = zipfile.ZipInfo(k,date_time=(2026,12,26,0,0,0))
            meta.external_attr = 0o100644<<16
            z.writestr(meta,archive[k],compress_type=zipfile.ZIP_DEFLATED,compresslevel=9)
    data = stream.getvalue()
    with zipfile.ZipFile(BytesIO(data)) as z:
        assert z.testzip() is None and all(z.read(k)==v for k,v in archive.items())
    print(dict(covered),len(data),sha256(data).hexdigest())
    return data


if __name__=="__main__":
    p = ArgumentParser()
    p.add_argument("previous_hashes",type=Path)
    p.add_argument("--save",type=Path)
    p.add_argument("--first-only",action="store_true")
    args = p.parse_args()
    value = package(Path(os.environ["BASE"]).resolve(),args.previous_hashes,not args.first_only)
    if args.save:
        with args.save.open("xb") as f:
            f.write(value)
