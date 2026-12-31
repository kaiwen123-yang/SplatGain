"""Reconcile write-only motion changes, three actual maps and two independent reference clocks."""
import argparse
from itertools import product
from math import isfinite
from statistics import mean

from experiments.v9_check import HERE,OLD,table,index,emit
from experiments.v9_measure_check import output,diff,check_scores,METRICS
from experiments.v9_repose_check import TUM,COMMON,W,READS

NAMES=("tracker","time","reverse","rigid","global","fixed","profile","depth","image","reverse_fit","wide","long")
ARMS=("base","context","mass")
CLOCKS=("rgb","depth")
STATS=("anchor_mm","anchor_deg","rigid_mm","rigid_deg","adjacent_mm","adjacent_deg")
PAIRS=tuple((k,"tracker")for k in NAMES[1:])+(
    ("profile","global"),("profile","fixed"),("global","rigid"),("profile","time"),("profile","reverse_fit"),
    ("profile","image"),("profile","depth"),("long","profile"),("wide","profile"))


def verify():
    prior=index(table(OLD/"real_grid.csv"),"scene width arm")
    old=index(table(OLD/"real_grid_read.csv"),"scene width arm reader")
    fit=index(table(HERE/"motion_fit.csv"),"scene method",[TUM,NAMES])
    steps=index(table(HERE/"motion_iterations.csv"),"scene method iteration")
    poses=index(table(HERE/"motion_truth.csv"),"scene method clock",[TUM,NAMES,CLOCKS])
    maps=index(table(HERE/"motion_write.csv"),"scene method width arm",[TUM,NAMES,W,ARMS])
    scores=index(table(HERE/"motion_read.csv"),"scene method width arm reader",[TUM,NAMES,W,ARMS,READS])
    counts=0
    for (s,p),row in fit.items():
        n=int(prior[s,"160","base"]["writes"])
        assert int(row["writes"])==n and 2*n-1<=int(row["tracked"])<=2*n
        assert 0<float(row["mean_dt_ms"])<=float(row["max_dt_ms"])<=20.01
        assert int(row["sign"])==(-1 if p.startswith("reverse")else 0 if p in ("tracker","rigid","global")else 1)
        updates=int(row["updates"])
        assert updates==(0 if p in NAMES[:3]else 12 if p=="long"else 6)
        if updates==0:
            assert float(row["max_move_mm"])==float(row["max_turn_deg"])==0.
        counts+=updates
        for j in range(1,updates+1):
            v=steps[s,p,str(j)]
            assert (int(v["photo"])==0)==(p=="depth") and (int(v["geo"])==0)==(p=="image")
            assert 0<=float(v["relative_residual"])<1.e-6
            assert 0<float(v["information"])and 0<float(v["weighted_error"])<10.
        for t in CLOCKS:
            data=poses[s,p,t]
            assert int(data["matched"])==n-int(s=="1_desk2")
            assert all(0<=float(data[k])<1.e5 for k in STATS)
            assert float(data["rigid_mm"])<=float(data["anchor_mm"])+1.e-5
            if t=="rgb"and p in NAMES[:3]:
                assert all(data[k]==poses[s,"tracker",t][k]for k in STATS)
    assert len(steps)==counts and sum(int(fit[s,"profile"]["writes"])for s in TUM)==418
    for (s,p,w,a),v in maps.items():
        assert v["writes"]==fit[s,p]["writes"]
        n=int(v["points"])
        assert n>0 and int(v["size"])==148+20*n+(0 if a=="base"else 49+9*n+18476)
        assert 0<=int(v["extended"])<=int(v["retried"])<=int(v["calls"])
        assert 0<=float(v["max_error"])<=.001
        assert all(v[k]==maps[s,p,w,"base"][k]for k in ("writes","points","calls","retried","extended","max_error"))
    for (s,p,w,a,m),q in scores.items():
        check_scores(q,scores[s,p,w,a,"expected"],scores[s,p,w,"base",m])
        assert all(q[k]==old[s,w,"base",m][k]for k in ("views","valid","edge","r3_n","r7_n"))
    print("tracking, steps, poses, outputs, reads",len(fit),len(steps),len(poses),len(maps),len(scores))
    return scores,poses,fit


def summary(scores):
    for p,w,a,m in product(NAMES,W,ARMS,READS):
        for name,scenes in (("all",TUM),("common",COMMON)):
            yield dict(group=name,method=p,width=w,arm=a,reader=m,
                       **output([scores[s,p,w,a,m]for s in scenes]))


def changes(scores):
    for (p,b),w,a,m in product(PAIRS,W,ARMS,READS):
        pairs=[(scores[s,p,w,a,m],scores[s,b,w,a,m])for s in TUM]
        for k in METRICS:
            yield dict(method=p,baseline=b,width=w,arm=a,reader=m,**diff(pairs,TUM,k))


def trajectory(poses,fit):
    for p,t in product(NAMES,CLOCKS):
        r=[poses[s,p,t]for s in TUM]
        yield dict(method=p,clock=t,matched=sum(int(x["matched"])for x in r),
                   **{k:mean(float(x[k])for x in r)for k in STATS},
                   **{k:mean(float(fit[s,p][k])for s in TUM)for k in ("mean_move_mm","mean_turn_deg")},
                   solve_s=sum(float(fit[s,p]["elapsed_s"])for s in TUM))


if __name__=="__main__":
    if not __debug__:
        raise RuntimeError("assertions required")
    p=argparse.ArgumentParser()
    p.add_argument("--check",action="store_true")
    opt=p.parse_args()
    data,truth,f=verify()
    emit("motion_summary",summary(data),opt.check)
    emit("motion_change",changes(data),opt.check)
    emit("motion_error",trajectory(truth,f),opt.check)
