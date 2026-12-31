"""Pair actual changed parent files with a fixed foreground and the original maps."""
import argparse
from itertools import product
from math import isfinite
from statistics import mean

from experiments.v9_check import HERE,table,index,emit
from experiments.v9_partition_maps_check import verify_score,SEGMENTS,groups
from experiments.v9_measure_check import value,average,diff,METRICS,LOWER

MODES=("paired","pooled","centre","symmetric","reversed","weak","strong","strict","displaced","bounded")
LAYER="conditional_11"
TAGS=(*product(("base",*MODES),("plain",LAYER)),
      *((k,"analytic")for k in ("base","paired","weak","strong")),
      *((k,"restore")for k in ("paired","weak","strong")))
SIGNED=("ok10","close","miss","r3","r7")
COLOR=("psnr","ssim","lpips")


def verify():
    files=index(table(HERE/"trim_write.csv"),"scene arm",[SEGMENTS,MODES])
    r=index(table(HERE/"trim_read.csv"),"scene arm reader")
    assert len(TAGS)==29 and set(r)=={(s,a,m)for s in SEGMENTS for a,m in TAGS}
    extra=index(table(HERE/"partition_write.csv"),"scene arm")
    old=index(table(HERE/"partition_read.csv"),"scene arm reader")
    for (s,a),v in files.items():
        assert all(isfinite(float(x))for k,x in v.items()if k not in ("scene","arm"))
        ref=files[s,"paired"]
        assert all(v[k]==ref[k]for k in ("frames","points","size","visible","through","grouped"))
        n=int(v["points"])
        assert 29*n+197==int(v["size"])
        assert 0<=int(v["shifted"])<=int(v["changed"])<=n
        assert 0<=int(v["asymmetric"])<=int(v["involved"])<=n
        assert 0<=int(v["grouped"])<=int(v["through"])<=n
        assert 0<float(v["optical_integral"])<=1.001
        if a in ("centre","symmetric"):
            assert int(v["shifted"])==0
        if a=="bounded":
            assert float(v["max_mm"])<21.
    audit=index(table(HERE/"trim_boundary.csv"),"scene arm reader")
    affected=set()
    for (s,a,m),v in r.items():
        base=r[s,"base","plain"]
        difference=int(v["close"])-int(base["close"])-int(v["new_near"])+int(v["repaired_near"])
        if difference:
            # Check the raw transition pair and the total-count predicate separately.
            q=audit[s,a,m]
            assert all(q[k]==v[k]for k in ("valid","views","close"))
            assert q["earlier_add"]==v["new_near"]and q["earlier_remove"]==v["repaired_near"]
            assert int(q["other"])-int(q["prior"])==int(v["new_near"])-int(v["repaired_near"])
            assert q["old"]==base["close"]and abs(difference)<=int(q["affected"])
            verify_score(dict(v,new_near=q["added"],repaired_near=q["removed"]),base)
            affected.add((s,a,m))
        else:
            verify_score(v,base)
        parent=int(files[s,"paired"]["size"])
        if m=="plain":
            size=parent
        else:
            k="analytic"if m=="analytic"else LAYER
            size=parent+int(extra[s,k]["size"])+(parent if m=="restore"else 0)
        assert int(v["size"])==size
        if a=="base":
            prior=old[s,"empty"if m=="plain"else m,"core"]
            assert all(v[k]==prior[k]for k in ("valid","ok2","ok10","miss","close","r3_hit","r7_hit","sse","valid_sse"))
        if m=="restore":
            assert int(v["miss"])<=int(base["miss"])
            assert int(v["miss"])<=int(r[s,a,LAYER]["miss"])
    assert set(audit)==affected and len(affected)==4
    print("quantized fields",len(files),"actual readouts",len(r),"boundary checks",len(affected))
    return r,files


def passed(row,other,keys):
    for k in keys:
        a,b=value(row,k),value(other,k)
        if a is None or b is None:
            return False
        if k=="close"and b<=a:
            return False
        if (a>b if k in LOWER else a<b):
            return False
    return True


def report(data,files):
    for group,scenes,src in groups():
        if src!="write":
            continue
        for a,m in TAGS:
            rows=[data[s,a,m]for s in scenes]
            direct=[data[s,"base","plain"]for s in scenes]
            changes=[files[s,a]for s in scenes]if a!="base"else[]
            yield dict(group=group,policy=a,foreground=m,conditions=len(rows),mean_bytes=mean(int(q["size"])for q in rows),
               **{k:average(value(q,k)for q in rows)for k in METRICS},
               **{k:sum(int(q[k])for q in rows)for k in
                  ("valid","r3_hit","r7_hit","gain","harm","new_near","repaired_near")},
               **{"count_"+k:sum(int(q[k])for q in rows)for k in ("ok10","ok2","close","miss","distant","r3_n","r7_n")},
               **{k:sum(int(q[k])for q in changes)for k in ("shifted","changed","outside")},
               shape_pass=sum(passed(u,v,SIGNED)for u,v in zip(rows,direct,strict=True)),
               all_pass=sum(passed(u,v,(*SIGNED,"ok2",*COLOR))for u,v in zip(rows,direct,strict=True)))


def effects(data):
    for group,scenes,src in groups():
        if src!="write":
            continue
        for a,m in TAGS:
            if (a,m)==("base","plain"):
                continue
            controls=[("base","plain")]
            if a!="base"and m!="plain":
                controls.append(("base",LAYER if m=="restore"else m))
            if a=="paired":
                controls.extend((k,m)for k in MODES if (k,m)in TAGS and k!="paired")
            for b,n in controls:
                for k in METRICS:
                    pairs=[(data[s,a,m],data[s,b,n])for s in scenes]
                    yield dict(group=group,policy=a,foreground=m,reference=b,layer=n,**diff(pairs,scenes,k))


if __name__=="__main__":
    if not __debug__:
        raise RuntimeError("assertions required")
    p=argparse.ArgumentParser()
    p.add_argument("--check",action="store_true")
    a=p.parse_args()
    raw,files=verify()
    emit("trim_summary",report(raw,files),a.check)
    emit("trim_effect",effects(raw),a.check)
