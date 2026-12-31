"""Reproduce the predeclared six-recording comparison and secondary extraction tables offline."""
import argparse
import csv
from hashlib import sha256
import io
from itertools import product
from pathlib import Path
from statistics import mean
import subprocess
from experiments.v8_check import HERE,index,table
from experiments.v8_cost_check import QUALITY,LOWER
from experiments.v8_ray_check import SEEDS,check
from experiments.v8_depth_check import MODES
from experiments.v8_residual_check import METHODS,OLDER

SIGNED="ec82544fd09aa4eadaf65ea612681d713590b967"
SITES=("1_plant","1_floor","2_pioneer_360","2_pioneer_slam2","3_large_cabinet","3_structure_notexture_near")
MODELS=(*OLDER,*METHODS)
NAMES=("compact","separate","go",*(f"{m}_{n}"for m,n in product(MODELS,SEEDS)))
assert len(NAMES)==39
FULL=tuple(s for s in SITES if s not in ("1_floor","3_structure_notexture_near"))
CONFIGS={"all":SITES,"complete":FULL,"pioneer":tuple(s for s in SITES if s.startswith("2_"))}


def source(tag):
    return table(HERE/("prospective_"+tag+".csv"))


def registration():
    root=HERE.parents[1]
    for name in ("manifest","programs","control","input","detail","data"):
        rel="results/v8/prospective_"+name+".csv"
        stored=subprocess.check_output(["git","show",SIGNED+":"+rel],cwd=root)
        assert stored.replace(b"\r\n",b"\n")== (root/rel).read_bytes().replace(b"\r\n",b"\n")
    for row in source("programs"):
        if not row["source"].startswith("compact_native/"):
            value=subprocess.check_output(["git","show",SIGNED+":"+row["source"]],cwd=root)
            assert sha256(value).hexdigest()==row["sha256"]
    albums=index(source("manifest"),"scene arm",[SITES,NAMES])
    admin=index(source("input"),"scene",[SITES])
    ext=index(source("control"),"scene",[SITES])
    q=index(source("query"),"scene",[SITES])
    detail=index(source("detail"),"scene arm",[SITES,NAMES[3:]])
    assert len({r["weights"]for r in albums.values()if r["weights"]})==36
    assert sum(int(v["bytes"])for v in albums.values())==669567088
    for s in SITES:
        r=admin[s,]
        ref=ext[s,]
        survey=q[s,]
        assert r["valid"]==ref["valid"]==ref["exact"]==survey["read"]==survey["go"]=="1"
        assert r["writes"]==ref["paired"]==ref["keyframes"]==survey["writes"]
        assert r["complete"]==survey["complete"]==str(int(s in FULL))
        assert r["queries"]==survey["queries"]
        assert float(ref["max_m"])<1.e-6 and float(ref["max_rad"])<1.e-6
        assert ref["field"]==albums[s,"go"]["field"]
        assert albums[s,"odds_11"]["weights"]==table(HERE/"protected_inference.csv")[0]["sha256"]
        for name in NAMES:
            entry=albums[s,name]
            assert entry["valid"]=="1" and len(entry["field"])==64
            for k in ("camera","sensor"):
                assert entry[k]==r[k]==ref[k]
            if name in NAMES[3:]:
                assert len(entry["weights"])==64 and entry["bytes"]==albums[s,"separate"]["bytes"]
                assert int(detail[s,name]["groups"])>0
    assert sum(int(r["above"])for r in detail.values())==2
    assert [sum(int(v[k])for v in q.values())for k in ("planned","writes","queries","lost")]==[860,779,169,3]
    return q


def verify():
    meta=registration()
    rows=index(source("score"),"scene arm",[SITES,NAMES])
    raw=index(source("depth"),"scene arm method",[SITES,("go","odds_11"),MODES])
    for s in SITES:
        check(rows,s,NAMES,rows[s,"compact"])
        assert rows[s,"go"]["views"]==meta[s,]["queries"]and rows[s,"go"]["lost"]==meta[s,]["lost"]
        for k,m in product(("go","odds_11"),MODES):
            a=raw[s,k,m]
            ref=rows[s,k]
            assert a["valid"]==ref["valid"] and a["miss"]==ref["miss"]
            assert int(a["valid"])==sum(int(a[v])for v in ("ok10","close","distant","miss"))
            assert int(a["ok10"])-int(ref["ok10"])==int(a["gain"])-int(a["harm"])
            if m=="expected":
                assert all(a[v]==ref[v]for v in ("ok2","ok10","close","distant","r3_hit","r7_hit","edge10"))
    assert sum(int(rows[s,"go"]["valid"])for s in SITES)==40174439
    return rows,raw


def compared(d):
    for group,sites in CONFIGS.items():
        for k in (*MODELS,"compact","separate","go"):
            for key in QUALITY:
                seeds=SEEDS if k in MODELS else ("11",)
                def delta(s,n):
                    ref=k+"_"+n if k in MODELS else k
                    return float(d[s,"odds_"+n][key])-float(d[s,ref][key])
                by_scene={s:mean(delta(s,n)for n in seeds)for s in sites}
                by_seed=[mean(delta(s,n)for s in sites)for n in seeds]
                omitted=[mean(x for s,x in by_scene.items()if s!=j)for j in sites]
                sign=-1 if key in LOWER else 1
                yield dict(group=group,baseline=k,metric=key,lower=int(sign<0),seeds=len(seeds),
                    sequences=len(sites),mean=mean(by_seed),wins=sum(v*sign>0 for v in by_scene.values()),
                    losses=sum(v*sign<0 for v in by_scene.values()),min_seed=min(by_seed),max_seed=max(by_seed),
                    omit_min=min(omitted),omit_max=max(omitted))


def summary(d,r):
    for group,sites in CONFIGS.items():
        for name in ("go","odds_11","compact","separate","plain_11","outer_11","pool_11"):
            for method in MODES if name in ("go","odds_11") else ("expected",):
                def value(s,key):
                    if method=="expected"or key not in ("ok10_pct","ok2_pct","close_pct","distant_pct","miss_pct"):
                        return float(d[s,name][key])
                    row=r[s,name,method]
                    return 100*int(row[key[:-4]])/int(row["valid"])
                yield dict(group=group,sequences=len(sites),arm=name,method=method,
                        **{k:mean(value(s,k)for s in sites)for k in QUALITY})


def output(filename,content,verify_only):
    lines=list(content)
    buf=io.StringIO()
    out=csv.DictWriter(buf,fieldnames=list(lines[0]),lineterminator="\n")
    out.writeheader()
    out.writerows(lines)
    dest=HERE/(filename+".csv")
    if verify_only:
        assert buf.getvalue()==dest.read_text(encoding="utf8")
    else:
        dest.write_bytes(buf.getvalue().encode())
    print(filename,len(lines))


if __name__=="__main__":
    if not __debug__:
        raise RuntimeError("enable assertions")
    p=argparse.ArgumentParser()
    p.add_argument("--check",action="store_true")
    a=p.parse_args()
    rows,depth=verify()
    print("verified",len(rows),len(depth),SIGNED)
    output("prospective_effects",compared(rows),a.check)
    output("prospective_summary",summary(rows,depth),a.check)
