"""A new run owns only its own files. The v8/v9 tree is read-only evidence."""
import csv
import json
import os
from pathlib import Path
import re
import subprocess
from itertools import product

TUM = ("1_desk","1_desk2","1_xyz","1_room")
SYNTH = tuple(f"{i}_{noise}_intact_natural" for i,noise in product(range(4),("clean","noise")))
LAPS = ("lap1","lap2","lap3")
DEV = TUM + SYNTH + LAPS
CASES = dict(A=TUM + SYNTH, B=LAPS, C=("1_xyz","1_desk","1_desk2","1_room"),
             D=("1_room","1_desk","1_desk2","1_xyz"))
SEEDS = (11,29,47)
KINDS = ("joint","plain","outer","pool")
CODE = Path(__file__).resolve().parents[1]


def run_root():
    name = os.environ["SG_BATCH"]
    if not re.fullmatch("v10_[a-z0-9_]+",name):
        raise ValueError("unknown campaign")
    return Path(os.environ["SG_RUN"])/name


def digest(p):
    with Path(p).open("rb") as f:
        return __import__("hashlib").file_digest(f,"sha256").hexdigest()


def record(p, obj):
    tmp = p.with_suffix(p.suffix+".part")
    with tmp.open("x") as f:
        json.dump(obj,f,allow_nan=False,sort_keys=True)
    if p.exists():
        raise FileExistsError(p)
    tmp.rename(p)


def write_table(p,rows):
    assert rows
    with p.open("x", newline="") as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]),lineterminator="\n")
        w.writeheader()
        w.writerows(rows)


def check_code(root):
    lock=json.loads((root/"revision.json").read_text())
    if subprocess.check_output(["git","rev-parse","HEAD^{tree}"],text=True).strip()!=lock["tree"]:
        files=subprocess.check_output(["git","diff","--no-renames","--diff-filter=MDT","--name-only",lock["commit"],"HEAD","--",
                                       "experiments","src"],text=True)
        if files:
            raise RuntimeError("source changed during this campaign")
    assert not subprocess.check_output(["git","status","--porcelain","--","src","experiments"])
    assert digest(root/"visible.so")==lock["kernel"] and digest(root/"visible.cu")==lock["compiled"]
    return lock


def seal(folder,meta):
    inventory={f.relative_to(folder).as_posix():digest(f) for f in sorted(folder.rglob("*")) if f.is_file()}
    assert inventory and not any(f.is_symlink() for f in folder.rglob("*"))
    record(folder/"seal.json",dict(files=inventory,info=meta))
    return digest(folder/"seal.json")


def verify(folder, signature=None):
    f=folder/"seal.json"
    if signature is not None:
        assert digest(f)==signature
    rec=json.loads(f.read_text())
    assert rec["files"] and {p.relative_to(folder).as_posix() for p in folder.rglob("*")
                             if p.is_file() and p!=f}==set(rec["files"])
    for name,h in rec["files"].items():
        path=folder/name
        assert path.resolve().is_relative_to(folder.resolve()) and not path.is_symlink()
        assert path.stat().st_size>0 and digest(path)==h
    return rec["info"]


def acceptance(numbers):
    """Require real, intact and untapped fit-only actions on two source recordings."""
    assert len(numbers)==60 and len({r["window"] for r in numbers})==60
    hits = {r["window"] for r in numbers if r["feasible"] and r["missed"]}
    return len({s.split("_")[0] for s in hits})>=2, len(hits)
