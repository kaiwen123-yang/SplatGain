"""Recover CPU motion accuracy and full-process costs without a workstation or cameras."""
import argparse
from itertools import product
from statistics import mean,median
from unittest.mock import patch

from experiments.v9_check import HERE,table,index,emit
from experiments import v8_cost_check as cost,v8_color_clock_check as source
from experiments.v8_color_clock_check import TUM,RUNS

ARMS=("go","profile","original","ahead","quick","image","balanced")
LOOKAHEAD=("ahead","balanced","image")
UPDATES={"profile":6,"ahead":6,"quick":3,"image":6,"balanced":4}
PERM=(ARMS,("quick","image","profile","go","balanced","original","ahead"),
      ("balanced","original","ahead","go","profile","quick","image"),
      ("image","quick","original","balanced","profile","go","ahead"))


def motion():
    c=index(table(HERE/"native_equations.csv"),"phase",[("0","6","12","3")])
    r=index(table(HERE/"native.csv"),"scene method",[TUM,("profile","image")])
    assert all(int(v["counts"])>0 and max(float(v[k])for k in ("relative_h","relative_g"))<1.e-13 for v in c.values())
    for (s,kind),v in r.items():
        assert int(v["steps"])==6 and int(v["channels"])==int(v["writes"])*160*120*3
        assert 0<=float(v["mean_mm"])<=float(v["max_mm"])<2.
        assert 0<=float(v["mean_mrad"])<=float(v["max_mrad"])<2.
        assert 0<=float(v["worst_motion"])<1.e-6 and int(v["max_channel"])==1
        assert abs(int(v["changed"])/int(v["channels"])-float(v["mae"]))<1.e-9
        assert v["changed"]==r[s,"profile"]["changed"]
    assert sum(int(r[s,"profile"]["changed"])for s in TUM)==949
    print("CPU assembly",len(c),"trajectory comparisons",len(r))


def verify():
    with patch.object(cost,"HERE",HERE):
        clocks,scores,rows=cost.load("clock",ARMS,RUNS)
    assert len(clocks)==224 and len(scores)==232 and len(rows)==56
    records=table(HERE/"clock.csv")
    order=list(dict.fromkeys((v["rep"],v["arm"])for v in records))
    by={(r["arm"],r["rep"]):r for r in rows}
    for i,j in enumerate(RUNS):
        seq=PERM[i%4]if i<4 else PERM[i%4][::-1]
        assert order[i*7:i*7+7]==[(j,name)for name in seq]and abs(seq.index("go")-seq.index("profile"))==1
        for a in ARMS:
            v=by[a,j]
            group=[clocks[s,a,j]for s in TUM]
            assert [t["scene"]for t in sorted(group,key=lambda t:int(t["position"]))]==list(TUM[i%4:]+TUM[:i%4])
            for row in group:
                assert int(row["width"])==160 and int(row["samples"])>0
                assert int(row["lookahead"])==int(a in LOOKAHEAD)
                assert int(row["updates"])==UPDATES.get(a,0)
                assert (row["camera"]!=row["adjusted_camera"])==(a in UPDATES)
                if a in UPDATES:
                    assert len(row["adjusted_sensor"])==len(row["adjusted_camera"])==64
                    assert 0<float(row["equations_s"])<=float(row["motion_s"])<=float(row["initial_s"])
                    assert float(row["worst_motion"])<1.e-6
                    ref=clocks[row["scene"],"profile"if a=="ahead"else a,"0"]
                    assert all(row[k]==ref[k]for k in ("adjusted_sensor","adjusted_camera"))
                if a!="go":
                    assert int(row["size"])==29*int(row["points"])+197+18476
                    assert int(row["active"])>0
            v.update(position=seq.index(a),foreign=int(v["foreign"]),unknown=int(v["unknown"]),
                     samples=int(group[0]["samples"]),
                     additional_s=sum(float(x["extra_s"])for x in group),
                     motion_s=sum(float(x["motion_s"])for x in group),
                     equations_s=sum(float(x["equations_s"])for x in group),
                     other=(int(group[0]["group_usage_usec"])/1.e6-v["cpu_s"])/v["process_s"])
    return by,scores


def stability(values,scores):
    for a in ARMS[1:]:
        for name,screen in (("all",()),("paired",("go",a)),("complete",ARMS)):
            ids=[j for j in RUNS if source.screened(values,screen,j)]
            if len(ids)<2:
                if screen:
                    continue
                raise ValueError("no timing pairs")
            def ratio(ex):
                def cost_of(k):
                    return median(values[k,j]["process_s"]for j in ids if j!=ex)
                return cost_of("go")/cost_of(a)
            bounds=[ratio(i)for i in ids]
            for k in ("go",a):
                views=[scores[s,k+"_"+j]for j,s in product(ids,TUM)]
                yield dict(group=name,target=a,arm=k,pairs=len(ids),low=min(bounds),high=max(bounds),
                           r3=mean(100*int(v["r3_hit"])/int(v["r3_n"])for v in views),
                           r7=mean(100*int(v["r7_hit"])/int(v["r7_n"])for v in views),
                           motion_s=median(values[k,j]["motion_s"]for j in ids),
                           equations_s=median(values[k,j]["equations_s"]for j in ids))


if __name__=="__main__":
    if not __debug__:
        raise RuntimeError("enable assertions")
    p=argparse.ArgumentParser()
    p.add_argument("--check",action="store_true")
    p.add_argument("--native",action="store_true")
    opt=p.parse_args()
    motion()
    if not opt.native:
        values=verify()
        with patch.object(source,"ARMS",ARMS):
            for k,fn in (("pairs",source.pairs),("profiles",source.profiles),("summary",source.summary),
                         ("stability",stability)):
                emit("clock_"+k,fn(*values),opt.check)
