"""Audit synthetic depth references, pose errors and the paired effect of each intervention."""
import argparse
from itertools import product
from math import isfinite,log10
from statistics import mean

from experiments.v8_check import HERE,index,table
from experiments.v8_cost_check import QUALITY
from experiments.v8_icl_input_check import IDS,SENSORS,HISTORY,MOTION,LABELS,COUNT
from experiments.v8_icl_index_check import SOURCE,DENSE,verify as registration
from experiments.v8_factor_check import SEEDS,KINDS
from experiments.v8_joint_check import output

PROTOCOL={"source":(*SOURCE,"old__separate","old__full_joint_11"),"dense":DENSE,"external":("go",)}
GROUPS=("hidden","kept","mesh")
COMBINATIONS=tuple(product(SENSORS,HISTORY,MOTION))
MEASURES=(*QUALITY,"hidden10","kept10","hidden_near","kept_near","mesh10","mesh2","mesh_cap_mm",
          "r3_pct","r7_pct","edge10_pct")
POSE=("position_mm","rotation_mrad")
AGGREGATES=tuple(f"{variant}_{k}"for variant,k in product(("full","checked"),KINDS))


def validate():
    registration()
    obs=index(table(HERE/"icl_score.csv"),"scene family arm")
    zones=index(table(HERE/"icl_zones.csv"),"scene family arm group")
    motion=index(table(HERE/"icl_motion.csv"),"scene arm",[LABELS,SOURCE])
    expected={(s,f,k)for f,arms in PROTOCOL.items()for s,k in product(LABELS,arms)}
    assert len(obs)==2496 and set(obs)==expected
    assert len(zones)==7488 and set(zones)=={(*a,b)for a,b in product(expected,GROUPS)}
    for (s,f,a),r in obs.items():
        assert all(isfinite(float(x)) for k,x in r.items() if k not in ("scene","arm","family")and x)
        input_case=s[0]+"_clean_intact_natural"
        root=obs[input_case,"source","separate"]
        for k in ("channels","views","valid","edge","lost","r3_n","r7_n"):
            assert root[k]==r[k],(s,f,a,k)
        assert int(r["views"])==len(range(5,COUNT[int(s[0])]+1,40))
        assert int(r["lost"])==0 and int(r["channels"])==int(r["views"])*640*480*3
        assert int(r["valid"])==sum(int(r[k])for k in ("miss","ok10","close","distant"))
        assert 0<=int(r["ok2"])<=int(r["ok10"])<=int(r["hits"])<=int(r["valid"])
        assert all(0<=int(r[k+"_hit"])<=int(r[k+"_n"])for k in ("r3","r7"))
        assert abs(float(r["psnr"])-10.*log10(int(r["channels"])*255**2/int(r["sse"])))<1.e-8
        for k in ("miss","ok2","ok10","close","distant","edge10"):
            n=r["edge"] if k=="edge10" else r["valid"]
            assert abs(100.*int(r[k])/int(n)-float(r[k+"_pct"]))<1.e-8
        anchor="dense" if f=="external"else f
        old=obs[s,anchor,"separate"]
        assert int(r["net"])==int(r["ok10"])-int(old["ok10"])==int(r["gained"])-int(r["harmed"])
        for g in GROUPS:
            z=zones[s,f,a,g]
            ref=zones[s,anchor,"separate",g]
            assert z["valid"]==zones[input_case,"source","separate",g]["valid"]
            assert int(z["valid"])==sum(int(z[k])for k in ("miss","ok10","close","distant"))
            assert int(z["ok10"])-int(ref["ok10"])==int(z["fixed"])-int(z["damaged"])
            assert 0.<=float(z["abs_cap_m"])<=.300001*int(z["valid"])
        for k in ("miss","close","distant","ok2","ok10","valid","gained","harmed"):
            m={"gained":"fixed","harmed":"damaged"}.get(k,k)
            assert int(r[k])==sum(int(zones[s,f,a,g][m])for g in ("hidden","kept"))
    for (s,a),row in motion.items():
        assert int(row["cameras"])==len(range(1,COUNT[int(s[0])]+1,8))//2
        assert all(isfinite(float(row[k]))and float(row[k])>=0 for k in (*POSE,"position_median","rotation_median"))
        if a in ("separate","stay","edit_old"):
            zero=s.endswith("natural")
            assert abs(float(row["position_mm"])-(0 if zero else 20.))<.001
            assert abs(float(row["rotation_mrad"])-(0 if zero else 10.))<.001
        if a in ("independent","camera_only","edit_new"):
            alt="direct"if a=="independent"else"full_joint_11"
            assert all(row[k]==motion[s,alt][k] for k in POSE)
    return obs,zones,motion


def options(f):
    simple=tuple(k for k in PROTOCOL[f]if not any(k==label+"_"+n for label,n in product(AGGREGATES,SEEDS)))
    grouped=tuple(a for a in AGGREGATES if all(a+"_"+n in PROTOCOL[f] for n in SEEDS))
    return (*simple,*grouped)


def arms(f,k):
    return (k,)if k in PROTOCOL[f] else tuple(k+"_"+n for n in SEEDS)


def records(obs,zones,motion):
    data={}
    for (s,f,k),r in obs.items():
        v={name:float(r[name])for name in (*QUALITY,"edge10_pct")}
        for a in ("r3","r7"):
            assert int(r[a+"_n"])>0
            v[a+"_pct"]=100.*int(r[a+"_hit"])/int(r[a+"_n"])
        for part in GROUPS:
            z=zones[s,f,k,part]
            v[part+"10"]=100.*int(z["ok10"])/int(z["valid"])
            if part=="mesh":
                v["mesh2"]=100.*int(z["ok2"])/int(z["valid"])
                v["mesh_cap_mm"]=1000.*float(z["abs_cap_m"])/int(z["valid"])
            else:
                v[part+"_near"]=100.*int(z["close"])/int(z["valid"])
        if f=="source" and k in SOURCE:
            v.update({a:float(motion[s,k][a])for a in POSE})
        data[s,f,k]=v
    return data


def summary(data):
    for f in PROTOCOL:
        for (sensor,history,condition),k in product(COMBINATIONS,options(f)):
            key=arms(f,k)
            raw=[data["_".join((i,sensor,history,condition)),f,n]for i,n in product(IDS,key)]
            yield dict(family=f,sensor=sensor,history=history,condition=condition,model=k,
                       trajectories=4,seeds=len(key),
                       **{m:mean(v[m]for v in raw) if m in raw[0] else "" for m in (*MEASURES,*POSE)})


def effects(data):
    metrics=("ok10_pct","ok2_pct","close_pct","miss_pct","psnr","hidden10","kept10","mesh10","r3_pct")
    comparisons=[("source","full_joint",c)for c in ("separate","direct","full_plain","full_pool","full_outer","full_unpaired")]
    comparisons.extend(("dense","full_joint",c)for c in ("separate","direct","full_plain","full_pool","full_outer"))
    comparisons.extend([("source","full_joint_11",c)for c in ("camera_only","independent","stay","muted","nobias",
                       "old__full_joint_11","edit_old","edit_new","wrong","geometry")])
    comparisons.extend([("dense","separate","go"),("dense","separate","base__separate"),
                        ("dense","full_joint_11","base__full_joint_11")])
    for f,a,b in comparisons:
        ref="external"if b=="go"else f
        for noise in SENSORS:
            names=arms(f,a)
            controls=arms(ref,b)
            fields=(*metrics,*POSE)if f=="source"and not b.startswith("old__")else metrics
            for k in fields:
                def delta(site,history,pose,n):
                    s="_".join((site,noise,history,pose))
                    return data[s,f,names[n]][k]-data[s,ref,controls[n%len(controls)]][k]
                cases={}
                for h,p in product(HISTORY,MOTION):
                    cases[h,p]=[[delta(site,h,p,n) for n in range(len(names))]for site in IDS]
                mixed=[[cases["gap","offset"][i][j]-cases["gap","natural"][i][j]-
                        cases["intact","offset"][i][j]+cases["intact","natural"][i][j]
                        for j in range(len(names))]for i in range(4)]
                for (h,p),matrix in [*cases.items(),(("interaction","interaction"),mixed)]:
                    tracks=[mean(t)for t in matrix]
                    seeds=[mean(v)for v in zip(*matrix,strict=True)]
                    yield dict(family=f,target=a,control=b,sensor=noise,history=h,condition=p,metric=k,
                          seeds=len(seeds),delta=mean(tracks),positive=sum(t>0. for t in tracks),
                          negative=sum(t<0. for t in tracks),minimum=min(tracks),maximum=max(tracks),
                          min_seed=min(seeds),max_seed=max(seeds))


if __name__=="__main__":
    if not __debug__:
        raise RuntimeError("enable assertions")
    p=argparse.ArgumentParser()
    p.add_argument("--check",action="store_true")
    args=p.parse_args()
    data=records(*validate())
    output("icl_summary",summary(data),args.check)
    output("icl_effects",effects(data),args.check)
