"""Audit committed model, exposure and map identities. No CUDA or sensor access is needed by default."""
from pathlib import Path
import argparse
import math
import os
from experiments.v7_protocol import stages,arms,ACTORS,SEEDS,ORDER,EXTERNAL,HELD,PLACE
from experiments.v7_inner_check import validate_scores,summary
from experiments.v7_results import PUBLIC,read,sha,verify_group

ANCHOR=dict(stages())["anchor"]
FAMILIES={"G":"owner","H":"comp","I":"rest"}


def weights(d):
    ids={}
    for family,prefix in FAMILIES.items():
        for suffix in ("fit","local"):
            rows=read(d/f"{prefix}_{suffix}_models.csv")
            for v in rows:
                k=v["kind"]
                j=int(v["seed"])
                assert j in SEEDS and k in ACTORS[family] and int(v["steps"])==9600
                assert (family,j,k)not in ids
                ids[family,j,k]=v["weights"]
    assert len(ids)==len(set(ids.values()))==63
    return ids


def registry(d,root=None):
    ids=weights(d)
    results=read(d/"registered_weights.csv")
    assert len(results)==63
    assert {(r["family"],int(r["seed"]),r["kind"]):r["sha256"]for r in results}==ids
    sources=read(d/"registered_sources.csv")
    assert len(sources)==len({r["file"]for r in sources})
    for r in sources:
        p=r["file"].replace("__","/")
        if p.startswith("results/v7/"):
            assert sha(d/Path(p).name)==r["sha256"]
        else:
            # Git blobs use LF; portable Windows copies may use CRLF.
            import hashlib
            f=Path(__file__).resolve().parents[1]/p
            assert hashlib.sha256(f.read_bytes().replace(b"\r\n",b"\n")).hexdigest()==r["sha256"]
    fields=read(d/"registered_fields.csv")
    measured=read(d/"registered_costs.csv")
    starts={r["scene"]:r for r in read(d/"object_held_features.csv")}
    target={k:{r["scene"]:r for r in read(d/f"object_held_{name}.csv")}
            for k,name in zip(EXTERNAL,("external","full"),strict=True)}
    assert len(fields)==2310 and len(measured)==2244
    assert [r["scene"]for r in fields]==[s for s in HELD for a in arms()]
    index={(r["scene"],r["arm"]):r for r in fields}
    timing={(r["scene"],r["arm"]):r for r in measured}
    assert len(fields)==len(index)and len(timing)==len(measured)
    for s in HELD:
        assert tuple(r["arm"]for r in fields if r["scene"]==s)==arms()
        for a in arms():
            q=index[s,a]
            assert len(q["field"])==64 and int(q["points"])>0
            if a in EXTERNAL:
                old=target[a][s]
                assert all(q[k]==old[k]for k in ("field","points"))
                assert q["model"]==old["mapper"]and q["source"]==old["sensor"]
                continue
            assert q["source"]==starts[s]["field_sha"]
            assert int(q["size"])==72+20*int(q["points"])
            assert 0<=int(q["shrunk"])<=int(q["possible"])<=int(q["opening"])
            if a in ANCHOR:
                assert q["model"]=="none"
                if a in ("protected","candidate"):
                    assert q["field"]==starts[s][a+"_sha"]
                continue
            family,j,k,mode=a.split("_")
            assert q["model"]==ids[family,int(j),k]
            record=timing[s,a]
            assert min(float(record[key])for key in ("load_s","infer_s","update_s","peak_bytes"))>0.
            assert record["update_s"]==q["elapsed"]
            if mode=="stereo":
                assert int(record["birth"])>=int(record["extra"])>=0
            else:
                assert record["birth"]==record["extra"]=="0"
    if root:
        from experiments.v7_object_test import REGISTRY,inventory
        for k,items in zip(REGISTRY,inventory(),strict=True):
            assert [{a:str(b)for a,b in t.items()}for t in items]==read(d/(k+".csv"))
    print("registered",len(ids),len(fields),len(timing),len(sources))


def internal(d,root,name):
    assert name in dict(stages())and name!="anchor"
    key=name.lower()
    methods=(*ANCHOR,*dict(stages())[name])
    rows=read(d/("calibration_"+key+"_scores.csv"))
    validate_scores(rows,PLACE,methods)
    old={(v["scene"],v["arm"]):v for v in read(d/"inner_scores.csv")}
    for t in rows:
        if t["arm"]in ("protected","candidate","analytic"):
            b=old[t["scene"],"analytic_main"if t["arm"]=="analytic"else t["arm"]]
            for k in ("valid","obj3_n","obj7_n","object_n","flat3_n","pattern3_n"):
                assert t[k]==b[k]
            if t["arm"]!="analytic":
                for k in ("ok2","ok10","miss","obj3_hit","obj7_hit","sse"):
                    assert t[k]==b[k]
    if root:
        verify_group(root,"registered_validation_"+key,4)
        verify_group(root,"calibration_"+key,4)
        assert rows==[t for s in PLACE for t in read(d/("calibration_"+key+"_"+s+".csv"))]
    print(name,len(rows))
    summary(rows,methods)


def external(d,root):
    registry(d,root)
    rows=read(d/"held_object_scores.csv")
    validate_scores(rows,HELD,arms())
    assert [(q["scene"],q["arm"])for q in rows]==[(s,a)for s in HELD for a in arms()]
    for t in rows:
        assert all(math.isfinite(float(t[k]))for k in
           ("ok2_pct","ok10_pct","mae_cm","lpips","psnr","ssim","miss_pct","close_pct"))
        assert int(t["hits"])+int(t["miss"])==int(t["valid"])
    if root:
        verify_group(root,"held_object",len(HELD))
        assert rows==[r for s in HELD for r in read(d/f"held_object_{s}.csv")]
    print("scored",len(rows),"views",sum(int(t["views"])for t in rows))


if __name__=="__main__":
    cli=argparse.ArgumentParser()
    cli.add_argument("--live",action="store_true")
    cli.add_argument("--part",required=True,choices=("registry","external",*list(dict(stages()))[1:]))
    opts=cli.parse_args()
    root=Path(os.environ["SG_RUN"])if opts.live else None
    d=root/"results"if root else PUBLIC
    if opts.part=="registry":
        registry(d,root)
    elif opts.part=="external":
        external(d,root)
    else:
        internal(d,root,opts.part)
