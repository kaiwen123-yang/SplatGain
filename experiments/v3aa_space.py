"""Measure XFS extent union before and after exact-block sharing. No deletion or path changes."""
from pathlib import Path
from collections import defaultdict
import os
import sys
import stat
import fcntl
import struct
import subprocess
from experiments.v3h_stream_report import read,publish
from experiments.v3h_render import digest
from experiments.v3q_storage import share

BASE = Path(os.environ["BASE"])
PUB = Path(__file__).resolve().parents[1]/"results/v3aa"


def extent_union(group):
    spans = []
    for p in group:
        with p.open("rb") as stream:
            pos = 0
            while pos<p.stat().st_size:
                buf = bytearray(32+56*1024)
                struct.pack_into("=QQIIII",buf,0,pos,2**64-1-pos,1,0,1024,0)
                fcntl.ioctl(stream.fileno(),0xc020660b,buf,True)
                count = struct.unpack_from("=I",buf,20)[0]
                if not count:
                    break
                for i in range(count):
                    logical,address,size,flags = struct.unpack_from("=QQQ16xI",buf,32+56*i)
                    if flags&0x6 or address<=0 or size<=0 or logical<pos:
                        raise ValueError("unresolved extent")
                    spans.append((address,address+size))
                    pos = logical+size
                if flags&1:
                    break
    total,top = 0,0
    for a,b in sorted(spans):
        total += max(0,b-max(top,a))
        top = max(top,b)
    return total


def families():
    # Sources and results have different storage roles. Only completed map outputs enter.
    for n in (1,2,3):
        p = BASE/"fields"/str(n)
        files = sorted(q for q in p.glob("*/field.npz") if not q.parent.name.startswith("limit_"))
        assert {p.parent.name for p in files}=={"full","half","oriented","project","rigid","single",
                                               "stale","support","transport","transport_project","tube_project"}
        for f in files:
            rec, = read(f.parent/"scores/summary.csv")
            assert digest(f)==rec["model"]
        yield "revisit",str(n),files
    for d in sorted((BASE/"run/maps").iterdir()):
        files = sorted(d.glob("*/map.npz"))
        if files:
            assert len(files)==19
            for f in files:
                rec, = read(f.parent/"sealed.csv")
                if f.parent.name=="anchor_0":
                    from splatgain.seedmap import SeedMap
                    assert SeedMap.load(f).fingerprint==rec["output_sha"]
                else:
                    assert f.stat().st_size==int(rec["map_bytes"])
                assert rec["scene"]==d.name
            yield "treatment",d.name,files
    for s in ("1_room","1_desk","1_desk2","1_xyz"):
        files = []
        for root in ("shared","separate","spacing"):
            for p in sorted((BASE/f"bench/{root}").glob("r*/"+s+"/*/map.npz")):
                assert (p.parent/"clock.json").is_file()
                files.append(p)
        assert len(files)==15
        yield "repeated_cpu",s,files
        files = []
        for root in ("shared","separate","spacing"):
            for p in sorted((BASE/f"bench/{root}").glob("r*/"+s+"/*/field.sg16")):
                rec, = read(p.parent/"summary.csv")
                assert rec["map_sha"]==digest(p)
                files.append(p)
        assert len(files)==39
        yield "repeated_gpu",s,files


def run(apply):
    assert BASE.resolve()==BASE and BASE.name=="SplatGain-v3v" and Path.cwd()==BASE/"repo"
    assert subprocess.check_output(["stat","-f","-c","%T",BASE],text=True).strip()=="xfs"
    head = subprocess.check_output(["git","rev-parse","origin/main"],text=True).strip()
    for file in ("results/v3z/clock_spacing_per_field.csv","results/v3v/field_receipts.csv","results/v3v/writers.csv"):
        assert subprocess.check_output(["git","show",head+":"+file])==Path(file).read_bytes()
    assert (BASE/"log/spacing.exit").read_text().strip()=="0"
    assert not (PUB/"shared_blocks.csv").exists()
    batches = list(families())
    candidates = [q for _,_,paths in batches for q in paths]
    assert len(batches)==18 and len(set(candidates))==len(candidates)
    disk = BASE.stat().st_dev
    for p in candidates:
        st = p.lstat()
        assert p.resolve()==p and p.is_relative_to(BASE) and st.st_nlink==1 and st.st_dev==disk
        assert stat.S_ISREG(st.st_mode) and p.suffix in (".npz",".sg16")
    active = set()
    for q in Path("/proc").glob("[0-9]*/fd/*"):
        try:
            active.add(Path(os.readlink(q)))
        except OSError:
            pass
    assert not active.intersection(candidates)
    print("checked",len(candidates),sum(q.stat().st_size for q in candidates),flush=True)
    before = [extent_union(group) for _,_,group in batches]
    if not apply:
        print("verified extents",sum(before),flush=True)
        return
    rows = []
    for (scope,name,files),prior in zip(batches,before,strict=True):
        evidence = [(p.stat().st_ino,p.stat().st_size,digest(p)) for p in files]
        assert len(set(x[0] for x in evidence))==len(files)
        shared = sum(share(files))
        for p,(inode,size,checksum) in zip(files,evidence,strict=True):
            assert (p.stat().st_ino,p.stat().st_size,digest(p))==(inode,size,checksum)
        final = extent_union(files)
        rows.append(dict(scope=scope,group=name,files=len(files),length=sum(r[1] for r in evidence),
                    before_union=prior,after_union=final,accepted_ranges=shared,union_decrease=prior-final,version=head))
        print(scope,name,len(files),prior-final,flush=True)
        publish(BASE/"log","map_ranges_partial",rows)
    publish(PUB,"shared_blocks",rows)
    print("complete",sum(q["union_decrease"] for q in rows),flush=True)


if __name__=="__main__":
    run(sys.argv[1:]==["--apply"])
