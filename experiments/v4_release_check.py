"""Validate published aggregates against complete new and frozen evidence."""
import argparse
import csv
import json
from pathlib import Path
import os
import statistics as st
from experiments.v4_audit import KEYS,REF,SITES,read,timing,hashfile,merge


def corridor(rows):
    index={(int(r["fold"]),r["arm"]):r for r in rows}
    assert len(rows)==len(index)==12
    for n in range(1,4):
        a=[index[n,name]for name in ("base","joint","plain","mute")]
        assert all(len({q[k]for q in a})==1 for k in ("valid","writes","views","absent","r3_count","r7_count"))
        assert int(a[0]["writes"])==(190,196,192)[n-1]
        for q in a:
            assert int(q["net"])==int(q["gained"])-int(q["harmed"])
            assert abs(sum(float(q[k]) for k in ("ok10_pct","miss_pct","distant_pct","close_pct"))-100)<1.e-8
            assert abs((float(q["ok10_pct"])-float(a[0]["ok10_pct"]))*int(q["valid"])/100-int(q["net"]))<1.e-5
        assert int(a[0]["gained"])==int(a[0]["harmed"])==0
    for name in ("base","joint","plain","mute"):
        a=[index[n,name]for n in (1,2,3)]
        assert [sum(int(q[k])for q in a) for k in ("views","valid","absent")]==[1158,182225898,6]
        print(name,"net",sum(int(q["net"])for q in a),
              [round(st.mean(float(q[k]) for q in a),6)for k in (*KEYS,"r3_three_shape_pct","r7_three_shape_pct")])


def local_check():
    root=Path(os.environ["SG_RUN"])
    from splatgain.v3x_compact import unpack
    book=root/"receipts"
    receipt=json.loads((book/"corridor.json").read_text())
    assert not receipt["failed"] and len(receipt["done"])==9
    for name,h in receipt["done"].items():
        p=book/("corridor_"+name+".json")
        assert hashfile(p)==h
        v=json.loads(p.read_text())
        assert v["exit"]==0 and hashfile(root/"log"/v["log"])==v["log_sha"]
        assert all(hashfile(root/f)==k for f,k in v["outputs"].items())
    for i in (1,2,3):
        p=root/"corridor"/str(i)
        header=json.loads((p/"inputs.json").read_text())
        block=json.loads((p/"sealed.json").read_text())
        for arm,r in block.items():
            f=p/arm/"field.sg16"
            assert r["map_id"]==hashfile(f) and len(unpack(f.read_bytes()))==r["points"]
            assert header["sensor"]==r["sensor"] and header["camera"]==r["camera"]
            assert hashfile(p/arm/"poses.f32")==r["pose_sha"]
    merge(root/"results","corridor")
    rows=read(root/"results/corridor.csv")
    # Explicit aggregate allowlist for the restricted replay.
    cols=("fold","arm","writes","views","absent","valid","hits",*KEYS,"distant_pct",
          "r3_count","r3_ok10_pct","r3_side_false_pct","r3_three_shape_pct","r7_count","r7_three_shape_pct",
          "gained","harmed","net","repaired_front","lost_front","newly_seen","newly_missing","new_front")
    with (root/"results/holdout.csv").open("w",newline="") as f:
        w=csv.DictWriter(f,fieldnames=cols,lineterminator="\n")
        w.writeheader()
        for q in rows:
            w.writerow({k:q[k]for k in cols})
    corridor(read(root/"results/holdout.csv"))


def contrasts(folder):
    t=read(folder/"clock.csv")
    r=read(folder/"timed.csv")
    def table(rows):
        return {(q["scene"],int(q["rep"]),q["arm"]):q for q in rows}
    times,data=map(table,(t,r))
    fields=(*KEYS,"r3_three_shape","r7_three_shape")
    for ref in ("v3","go"):
        n=0
        for s in SITES[:4]:
            local=[]
            for j in range(3):
                a,b=(data[s,j,k]for k in ("v4",ref))
                ratios=float(times[s,j,ref]["process_s"])/float(times[s,j,"v4"]["process_s"])
                delta={k:float(a[k])-float(b[k])for k in fields}
                bad=[k for k in KEYS if delta[k]*(-1 if k in ("mae_cm","miss_pct","lpips","close_pct") else 1)<=0]
                n+=int(not (set(bad)-{"close_pct"}) and ratios>=10)
                local.append(delta)
            print(s,"against",ref,*[round(st.mean(q[k]for q in local),6)for k in fields])
        print("paired",ref,n,"/ 12")


if __name__=="__main__":
    if not __debug__:
        raise RuntimeError("assertions required")
    parser=argparse.ArgumentParser()
    parser.add_argument("--local-corridor",action="store_true")
    parser.add_argument("--repeat",action="store_true")
    opt=parser.parse_args()
    if opt.local_corridor:
        local_check()
    else:
        d=REF/"v4"
        corridor(read(d/"holdout.csv"))
        if opt.repeat:
            d=d/"repeat"
        timing(d)
        contrasts(d)
