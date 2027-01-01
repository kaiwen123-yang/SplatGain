"""Read-only v10 status with explicit waiting, skipped and verified states."""
import argparse
import csv
import json
from math import isfinite,log10
from pathlib import Path
import subprocess
from itertools import product
from statistics import mean

from experiments.v10_protocol import CASES, DEV, SEEDS, KINDS, SYNTH, TUM, LAPS, digest, run_root
from experiments.v10_next import FITS, PACKS, NEED
from experiments.v10_queue import checked

HOME=Path(__file__).resolve().parents[1]/"results/v10"
ORDER=tuple(CASES)+PACKS+("Gate",)+FITS+("Maps","Read")
DEP={"Gate":NEED,**{j:("Gate",)for j in FITS},"Maps":FITS,"Read":("Maps",)}
READERS=("expected","band_ray")
ARMS={
    "A":"base order reverse measured paired signed opposite rolled".split(),
    "B":"base sparse projected flanks fixed wrong".split(),
    "C":"base trim strict trim_reverse trim_rolled return protected return_rolled".split(),
    "D":"base flat repeat visibility exposure joint dc invert".split(),
    "Read":["base","analytic",*(f"{k}_{n}" for n in SEEDS for k in
             (*KINDS,"mute","reverse","fixed","wrong","equal","no_adjust"))]}
CLOCK=("ok10","ok2","close","miss","distant","sse","r3_hit","r7_hit","valid","views")
EXTRA=("near2","far2","edge10","long_hit","r3_hit","r7_hit")


def rows(p):
    with p.open(encoding="utf-8")as f:
        return list(csv.DictReader(f))


def live(root,full):
    sessions=subprocess.run(["tmux","list-sessions","-F","#{session_name}"],capture_output=True,text=True)
    names=set(sessions.stdout.splitlines())
    states={}
    for j in ORDER:
        log=root/"logs"/(j+".log")
        info=root/"status"/(j+".json")
        waiting=[p for p in DEP.get(j,())if states[p] not in ("done","verified","skip")]
        detail=""
        if info.exists():
            meta=json.loads(info.read_text())
            if meta["exit"]!=0:
                state="failed"
            else:
                if full:
                    checked(root,j)
                state="verified" if full else "done"
                if (root/j/"skip.json").exists():
                    state="skip"
                if j=="Gate":
                    detail=str(json.loads((root/j/"decision.json").read_text())["check"])
                assert not waiting
                for f in (root/j).glob("*.csv"):
                    p=HOME/(j+"_"+f.name)
                    if full and p.exists():
                        assert digest(p)==digest(f)
        elif root.name+"_"+j in names:
            state="waiting" if waiting else "active"
            if waiting:
                detail=" ".join(waiting)
            else:
                if j in FITS:
                    hist=[l for l in log.read_text().splitlines() if l.startswith("fit ")]
                    detail=hist[-1] if hist else "checking prerequisites or first epoch"
                elif j in CASES or j=="Maps":
                    lines=log.read_text().splitlines()
                    detail="sealed %d read %d"%tuple(sum(l.startswith(k+" ") for l in lines)for k in ("sealed","read"))
                elif j=="Read":
                    detail=f"{len(list((root/j).glob('*.csv')))}/{len(DEV)} scenes"
        else:
            state="missing" if log.exists() else "not_launched"
        states[j]=state
        print(f"{j:<5} {state:<13} {detail}")
    if any(v in ("failed","missing")for v in states.values()):
        raise SystemExit(1)


def validate(stage,data):
    cases=DEV if stage=="Read" else CASES[stage]
    expected=set(product(cases,("held","query") if stage in ("A","B","Read")else ("query",),
                         READERS,ARMS[stage]))
    assert len(data)==len(expected)
    lookup={}
    for v in data:
        key=tuple(v[x]for x in ("scene","subset","reader","arm"))
        expected.remove(key)
        assert v["task"]==("E" if stage=="Read"else stage)
        lookup[key]=v
        for k,x in v.items():
            if k not in ("task","scene","arm","subset","reader"):
                assert isfinite(float(x))
        assert int(v["hits"])+int(v["miss"])==int(v["valid"])>0
        for group in (("ok10","close","distant"),("ok2","near2","far2")):
            assert sum(int(v[k])for k in group)==int(v["hits"])
        for k in ("long","r3","r7"):
            assert 0<=int(v[k+"_hit"])<=int(v[k+"_n"])
        assert int(v["near_to_good"])+int(v["near_to_miss"])<=int(v["removed_near"])
        assert abs(float(v["psnr"])-10*log10(255**2*480*640*3*int(v["views"])/int(v["sse"])))<1.e-9
    for (s,b,r,a),v in lookup.items():
        ref=lookup[s,b,r,"base"]
        assert all(v[k]==ref[k]for k in ("views","valid","r3_n","r7_n","edge","long_n"))
        assert all(v[k]==lookup[s,b,"expected",a][k]for k in ("sse","valid_sse","ssim","lpips"))
        for k,pos,neg in (("ok10","gain","harm"),("ok2","fixed2","broken2"),("close","added_near","removed_near")):
            assert int(v[k])-int(ref[k])==int(v[pos])-int(v[neg])
        if stage=="D":
            assert all(v[k]==ref[k]for k in (*CLOCK,*EXTRA)if k!="sse")
    if stage in ("C","D"):
        earlier={v["scene"]:v for v in rows(HOME.parent/"v9/clock_score.csv")if v["arm"]=="original_2"}
        for s in cases:
            base=lookup[s,"query","expected","base"]
            assert all(int(earlier[s][k])==int(base[k]) for k in CLOCK)
    if stage=="Read":
        for j in ("A","B"):
            for v in rows(HOME/f"{j}_quality.csv"):
                if v["arm"]=="base" or j=="B" and v["arm"]=="projected":
                    new=lookup[v["scene"],v["subset"],v["reader"],"base" if v["arm"]=="base" else "analytic"]
                    assert all(v[k]==new[k]for k in (*CLOCK,*EXTRA))
    return lookup


def values(row):
    z={k:float(row[k])for k in ("psnr","ssim","lpips")}
    for key in ("ok10","ok2","close","miss","distant","near2","far2",*EXTRA[2:]):
        n={"edge10":"edge","long_hit":"long_n","r3_hit":"r3_n","r7_hit":"r7_n"}.get(key,"valid")
        if int(row[n]):
            z[key]=100*int(row[key])/int(row[n])
    z["near_band"]=z["near2"]-z["close"]
    z["far_band"]=z["far2"]-z["distant"]
    return z


def summary(stage,lookup):
    groups=dict(fr1=TUM,clean=SYNTH[::2],noise=SYNTH[1::2],corridor=LAPS)
    for group,scenes in groups.items():
        for b,r in product(("query","held"),READERS):
            if (scenes[0],b,r,"base") not in lookup:
                continue
            def avg(arm):
                per=[values(lookup[s,b,r,arm])for s in scenes]
                return {k:mean(t[k] for t in per) for k in per[0] if all(k in t for t in per)}
            ref=avg("base")
            for arm in ARMS[stage]:
                q=avg(arm)
                yield dict(task=stage,group=group,subset=b,reader=r,arm=arm,
                           **{k:q[k]-ref[k] for k in q})


def inspect(limit):
    packets=[]
    for group in PACKS:
        entry=rows(HOME/f"{group}_opportunity.csv")
        assert {v["window"] for v in entry}=={f"fit{group[1]}_{i:02d}" for i in (*range(20),22,23)}
        assert len(entry)==22
        for v in entry:
            assert int(v["oracle_harm"])==int(v["oracle_near"])==0
            eligible=int(v["oracle_gain"])>0 and int(v["oracle_ok2"])>=0 and int(v["oracle_miss"])<=0
            a,b=int(v["oracle_r3"]),int(v["oracle_r7"])
            assert int(v["feasible"])==int(eligible and min(a,b)>=0 and a+b>0)
        packets.extend(v for v in entry if int(v["window"][-2:])<20)
    print("eligible fit windows",sum(int(v["feasible"])*int(v["missed"])for v in packets),len(packets))
    for j in (*CASES,"Read"):
        f=HOME/f"{j}_quality.csv"
        if not f.is_file():
            if limit:
                raise FileNotFoundError(f)
            continue
        data=rows(f)
        lookup=validate(j,data)
        print("reconciled",j,len(lookup))
        if j=="B":
            matches=rows(HOME/"B_pairs.csv")
            assert len(matches)==15 and {(v["scene"],v["arm"])for v in matches}==set(product(LAPS,ARMS["B"][1:]))
            for v in matches:
                assert int(v["old"])+int(v["new"])-int(v["paired"])==int(v["sites"])
                assert int(v["adjusted"])<=int(v["paired"]) and int(v["exact"])<=int(v["paired"])
        if j=="Read":
            writes=rows(HOME/"Maps_writes.csv")
            index={(v["scene"],v["arm"]):v for v in writes}
            assert len(writes)==len(index)==len(DEV)*(len(ARMS[j])-1)
            for s,k in product(DEV,ARMS[j][1:]):
                v=index[s,k]
                assert int(v["size"])==72+20*(2+int(v["slots"]))
                assert int(v["active"])==sum(int(v[x])for x in ("new","adjusted","retained"))
                if k.startswith("equal_"):
                    assert v["active"]==index[s,k.replace("equal_","joint_")]["active"]
                if k.startswith("fixed_"):
                    assert not int(v["turns"])
        for v in summary(j,lookup):
            if v["reader"]=="expected" and v["subset"]=="query" and v["arm"] in (
                    "signed","order","flanks","projected","trim","protected","joint","repeat","joint_11","plain_11"):
                print(j,v["group"],v["arm"],*(k+"="+format(v[k],"+.5f")
                          for k in ("ok2","ok10","close","miss","r3_hit","r7_hit","lpips")if k in v))


if __name__=="__main__":
    if not __debug__:
        raise RuntimeError("enable assertions")
    parser=argparse.ArgumentParser()
    parser.add_argument("--live",action="store_true")
    parser.add_argument("--full",action="store_true")
    opt=parser.parse_args()
    if opt.live:
        live(run_root(),opt.full)
    else:
        inspect(opt.full)
