"""Keep the observed depth, alternative optical readouts and physical file updates separate."""
import argparse
from itertools import product
from statistics import mean
from experiments.v9_check import HERE,table,index,emit
from experiments.v9_partition_maps_check import verify_score,SEGMENTS,groups
from experiments.v9_measure_check import value,average,diff,METRICS

METHODS=("order","reverse","direct","measured","both","misplaced")
READS=("front","symmetric","back","shift","intersection")
ALL=("base",*READS,*METHODS)


def verify():
    w=index(table(HERE/"order_write.csv"),"scene arm",[SEGMENTS,METHODS])
    r=index(table(HERE/"order_read.csv"),"scene arm",[SEGMENTS,ALL])
    prev=index(table(HERE/"partition_read.csv"),"scene arm reader")
    for (s,a),v in w.items():
        assert int(v["size"])==197+29*int(v["points"])
        assert all(v[k]==w[s,"order"][k]for k in ("size","points","both","writes","coverage"))
        assert 0<=int(v["both"])<=int(v["coverage"])<=int(v["points"])
        assert int(v["moved"])+int(v["skipped"])<=int(v["proposed"])<=int(v["points"])
        assert 0<=float(v["mean_mm"])<=float(v["max_mm"])<41.5
        if a in ("measured","both"):
            assert int(v["proposed"])<=int(w[s,"order"]["proposed"])
    for (s,a),v in r.items():
        base=r[s,"base"]
        verify_score(v,base)
        if a=="base":
            prev_map=prev[s,"empty","core"]
            assert all(v[k]==prev_map[k]for k in ("views","valid","ok10","ok2","close","r3_hit","r7_hit","sse","valid_sse"))
        assert int(v["near2"])+int(v["far2"])+int(v["miss"])+int(v["ok2"])==int(v["valid"])
        assert int(v["ok2"])-int(base["ok2"])==int(v["fixed2"])-int(v["broken2"])
        assert int(v["near2"])>=int(v["close"])and int(v["far2"])>=int(v["distant"])
        if a in READS:
            assert all(v[k]==base[k]for k in ("miss","sse","valid_sse","ssim","lpips"))
    print("verified",len(w),"maps",len(r),"readouts")
    return r,w


def summary(data,writes):
    for group,scenes,src in groups():
        if src!="write":
            continue
        for a in ALL:
            q=[data[s,a]for s in scenes]
            w=[writes[s,a]for s in scenes]if a in METHODS else []
            def band(near,full):
                return mean(100.*(int(t[near])-int(t[full]))/int(t["valid"])for t in q)
            yield dict(group=group,arm=a,source=("file"if w else "original"if a=="base"else "reader"),
                 conditions=len(q),near_band=band("near2","close"),far_band=band("far2","distant"),
                 **{k:average(value(v,k)for v in q)for k in METRICS},
                 **{k:sum(int(t[k])for t in q)for k in ("gain","harm","fixed2","broken2","new_near","repaired_near")},
                 shifted=sum(int(t["moved"])for t in w),skipped=sum(int(t["skipped"])for t in w),
                 mean_mm=mean(float(t["mean_mm"])for t in w)if w else "")


def effects(data):
    for group,scenes,src in groups():
        if src!="write":
            continue
        for a,b in ([(k,"base")for k in ALL[1:]]+[("symmetric","front"),("back","front"),
                      ("measured","direct"),("both","measured"),("both","misplaced"),("order","reverse")]):
            pairs=[(data[s,a],data[s,b])for s in scenes]
            for name in METRICS:
                yield dict(group=group,arm=a,reference=b,**diff(pairs,scenes,name))


if __name__=="__main__":
    if not __debug__:
        raise RuntimeError("assertions required")
    p=argparse.ArgumentParser()
    p.add_argument("--check",action="store_true")
    opt=p.parse_args()
    metrics,ledger=verify()
    emit("order_summary",summary(metrics,ledger),opt.check)
    emit("order_effect",effects(metrics),opt.check)
