"""Check all fixed v10 receipts and the reach of post-hoc per-pixel choices."""
import argparse
from datetime import datetime,timezone,timedelta
import csv
import io
import json
from itertools import product
import subprocess

from experiments.v10_protocol import DEV, digest, run_root
from experiments.v10_audit import HOME,READERS,ORDER,rows
from experiments.v10_queue import checked
from experiments.v10_next import approved
from experiments.v10_effects import GROUPS

STAGES=(*ORDER,"Pose","CD","Guard","Reach")


def verify_bounds():
    data=rows(HOME/"Reach_bounds.csv")
    by={(v["scene"],v["reader"]):v for v in data}
    assert len(data)==len(by)==30
    lookup={(v["scene"],v["reader"]):v for v in rows(HOME/"Read_quality.csv")
            if v["subset"]=="query"and v["arm"]=="base"}
    for k in product(DEV,READERS):
        v,ref=by[k],lookup[k]
        assert all(int(v[i])==int(ref[j]) for i,j in
                   (("views","views"),("valid","valid"),("good","ok10"),("near","close")))
        assert int(v["options"])==45
        assert 0<=int(v["repaired2"])<=int(v["repaired"])<=int(v["near"])-int(v["locked"])
        assert int(v["unguarded"])+int(v["guard_only"])==int(v["repaired"])
        assert int(v["repaired"])<=int(v["any_gain"])<=int(v["valid"])-int(v["good"])
    for m in READERS:
        for group,items in GROUPS.items():
            def number(col):
                return sum(int(by[s,m][col])for s in items)
            n=number("near")
            print(m,group,n,number("locked"),number("repaired"),number("repaired2"),
                  round(100*number("locked")/n,4),round(100*number("repaired")/n,4))
    return data


def collect(root):
    assert approved(root)
    zone=timezone(timedelta(hours=8))
    def local(t):
        return datetime.fromtimestamp(t/1e9,zone).strftime("%Y-%m-%d %H:%M:%S")
    for stage in STAGES:
        meta=checked(root,stage)
        assert not (root/stage/"skip.json").exists()
        assert meta["end_ns"]>=meta["start_ns"]
        sub=json.loads((root/stage/"seal.json").read_text())
        for f in (root/stage).glob("*.csv"):
            dest=HOME/(stage+"_"+f.name)
            if dest.is_file():
                assert digest(f)==digest(dest)
        assert subprocess.run(["tmux","has-session","-t","="+root.name+"_"+stage],
                                  stderr=subprocess.DEVNULL).returncode!=0
        yield dict(stage=stage,commit=meta["commit"],exit=meta["exit"],files=len(sub["files"]),
                   bytes=sum((root/stage/p).stat().st_size for p in sub["files"]),
                   start_bj=local(meta["start_ns"]),end_bj=local(meta["end_ns"]))


def main():
    if not __debug__:
        raise RuntimeError("enable assertions")
    p=argparse.ArgumentParser()
    p.add_argument("--live",action="store_true")
    p.add_argument("--write",action="store_true")
    args=p.parse_args()
    if args.write and not args.live:
        p.error("--write requires --live")
    verify_bounds()
    if args.live:
        data=list(collect(run_root()))
        s=io.StringIO()
        w=csv.DictWriter(s,fieldnames=list(data[0]),lineterminator="\n")
        w.writeheader()
        w.writerows(data)
        if args.write:
            with (run_root()/"summary.csv").open("xb")as f:
                f.write(s.getvalue().encode())
        else:
            assert (HOME/"summary.csv").read_bytes()==s.getvalue().encode()
    else:
        data=rows(HOME/"summary.csv")
        assert [r["stage"]for r in data]==list(STAGES)
        assert all(int(r["exit"])==0 and int(r["files"])>0 and int(r["bytes"])>0 for r in data)
    print("validated",len(data),"stages",sum(int(r["files"])for r in data),"receipt entries")


if __name__=="__main__":
    main()
