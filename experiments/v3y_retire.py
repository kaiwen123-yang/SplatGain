"""Verify published v3v score receipts before removing the locally reconstructed ledgers."""
import argparse
import fcntl
from pathlib import Path
import os
import stat
import subprocess
import re

from experiments.v3h_stream_report import read,publish
from experiments.v3h_render import digest
from experiments.v3j_protocol import keep,verify


def check_files(base,paths):
    info = {}
    for p in paths:
        st = p.lstat()
        if not (p.resolve()==p and p.is_relative_to(base) and stat.S_ISREG(st.st_mode) and
                st.st_nlink==1 and st.st_size>0):
            raise ValueError("not an independent regular file")
        info[p] = (st.st_ino,st.st_size,st.st_mtime_ns)
    assert len(paths)==len(info)
    for f in Path("/proc").glob("[0-9]*/fd/*"):
        try:
            name = Path(os.readlink(f))
        except OSError:
            continue
        if name in info:
            raise RuntimeError("ledger open by a live process")
    return info


def audit(base,origin,commit):
    assert base.name=="SplatGain-v3v" and base.resolve()==base and base==Path.cwd().parent
    assert Path.cwd()==base/"repo"
    assert origin.resolve()==origin and origin==base.parent/"SplatGain-v3r"/"corridor"
    assert re.fullmatch("[0-9a-f]{40}",commit)
    subprocess.run(["git","merge-base","--is-ancestor",commit,"origin/main"],check=True)
    pub = Path("results/v3v/corridor")
    for key in ("corridor_receipts.csv","corridor.csv","decisions.csv"):
        rel = pub/key
        assert subprocess.check_output(["git","show",commit+":"+str(rel)])==rel.read_bytes()
    for key in ("inputs","corridor"):
        assert (base/f"log/{key}.exit").read_text().strip()=="0"
    receipt = read(pub/"corridor_receipts.csv")
    assert len(receipt)==51 and len({(q["arm"],q["fold"]) for q in receipt})==51
    targets,folders,rows = [],[],[]
    for n in (1,2,3):
        root = base/f"boards/{n}"
        src = origin/f"paths/{n}"
        meta,_ = verify(src)
        blocks = keep(n)[1::3]
        assert len(blocks)==meta["anchors"]
        parent = origin/f"maps/{n}"
        assert (root/"input/pack").samefile(parent/"pack")
        assert all((parent/f"pack/{j}.npz").is_file() for j in range(len(blocks)))
        assert all((src/k).is_file() for k in ("prior.npz","track.npz","K.npy"))
        assert all((src/f"frames/{j}").is_file() for j in keep(n))
        for a in ("vjoint","vflat","vpool","limit_vjoint","limit_vflat","limit_vpool"):
            record, = [q for q in receipt if q["arm"]==a and int(q["fold"])==n]
            assert digest(root/a/"field.npz")==record["model"]
            assert record["track"]==meta["poses"] and record["inputs"]==meta["inputs"]
            h, = read(root/a/"scores/summary.csv")
            assert all(h[k]==record[k] for k in ("model","track","inputs","cameras","views","missing"))
            assert len(read(root/a/"scores/scores.csv"))==int(record["views"])
        d = root/"input/ledger"
        group = [d/f"{i}.npz" for i in blocks]
        for name in ("sealed.json","ledger.csv"):
            assert digest(d/name)==digest(parent/"ledger"/name)
            group.append(d/name)
        assert set(d.iterdir())==set(group)
        rows.append(dict(fold=n,source_groups=len(blocks),derivative_files=len(group),
                         logical_bytes=sum(p.stat().st_size for p in group),
                         ledger=digest(d/"ledger.csv"),maps=6,git_readback=commit))
        folders.append(d)
        targets.extend(group)
    assert len(targets)==2322
    info = check_files(base,targets)
    return info,folders,rows


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("commit")
    parser.add_argument("--apply",action="store_true")
    options = parser.parse_args()
    base,cor = Path(os.environ["BASE"]),Path(os.environ["COR"])
    with (base/"log/corridor-arm.lock").open("a") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        files,folders,rows = audit(base,cor,options.commit)
        print(len(files),sum(q["logical_bytes"] for q in rows),rows,flush=True)
        if options.apply:
            out = Path("results/v3y")
            assert not (out/"retired.csv").exists()
            for path,stamp in files.items():
                st = path.lstat()
                assert path.resolve()==path and st.st_nlink==1 and (st.st_ino,st.st_size,st.st_mtime_ns)==stamp
                path.unlink()
            for folder in folders:
                folder.rmdir()
                assert not folder.exists() and (folder.parent/"pack").is_dir()
            publish(out,"retired",rows)


if __name__=="__main__":
    main()
