"""Paired allocation of pose and physical surface edits. Reuse all signed diagonal controls."""
from itertools import product
import json
import os
import sys
from unittest.mock import patch
import torch

from experiments.v4_queue import ROOT,run,sha,atomic
from experiments.v4_controls import save
from experiments.v4_sources import read
from experiments.v8_joint_maps import DEST as ORIGINAL,SCENES,MODES,SEEDS
from experiments.v8_store import V7,init,gpu,parts,store,reopen
from experiments.v8_extra import SITES,recorded,data
from splatgain.v8_exchange import exchange,bank_parts

HOME=ROOT/"exchange"
LABELS=("raw","joint","unpaired")
PAIRS=tuple((c,e,n)for n in SEEDS for c,e in product(LABELS,repeat=2)if c!=e)
NAMES=tuple(f"{c}_{e}_{n}"for c,e,n in PAIRS)
REFERENCE=("separate",*(f"{k}_{n}"for n in SEEDS for k in LABELS[1:]))


def original(s,mode):
    folder=ORIGINAL/s/mode
    index={v["arm"]:v for v in json.loads((folder/"sealed.json").read_text())}
    fields={}
    for tag in REFERENCE:
        filename=folder/(tag+".bin")
        assert sha(filename)==index[tag]["field"] and filename.stat().st_size==index[tag]["size"]
        fields[tag]=filename.read_bytes()
    return fields


def name(k,n):
    return "separate"if k=="raw"else f"{k}_{n}"


def build(s):
    for mode in MODES:
        before=original(s,mode)
        home=HOME/s/mode
        home.mkdir(exist_ok=False,parents=True)
        assert all(exchange(buf,buf)==buf for buf in before.values())
        entries=[]
        for tag,(c,e,n)in zip(NAMES,PAIRS,strict=True):
            camera=before[name(c,n)]
            appearance=before[name(e,n)]
            result=exchange(camera,appearance)
            assert bank_parts(result)[0]==bank_parts(appearance)[0]
            entries.append(store(home,tag,result,len(appearance)))
        atomic(home/"sealed.json",entries)


@torch.inference_mode()
def grade(s):
    from experiments import v8_panel,v7_unseal
    init()
    if s in SITES:
        compact=("compact",(gpu(data(s)[-1]),),"standard")
    else:
        compact=next(v for v in v8_panel.maps(s,False)if v[0]=="compact")
    reference={(r["condition"],r["arm"]):r for r in read(ROOT/"results/joint_motion_score.csv")if r["scene"]==s}
    output=[]
    for mode in MODES:
        pairings={**original(s,mode),**dict(reopen(HOME/s/mode,NAMES))}
        fields=[compact]+[(k,tuple(gpu(g)for g in parts(buf)),"mix_rgb")for k,buf in pairings.items()]
        if s in SITES:
            folder=HOME/"audit"/s/mode
            (folder/"results").mkdir(parents=True,exist_ok=False)
            with recorded(),patch.multiple(v7_unseal,HERE=V7/"fresh",DEST=folder),patch.object(v8_panel,"probes",v7_unseal.probes):
                result=v8_panel.score(s,fields)
            baseline,=[r for r in read(V7/"results/fresh_queries.csv")if r["scene"]==s]
            assert json.loads((folder/"results"/(s+".json")).read_text())["hash"]==baseline["hash"]
        else:
            result=v8_panel.score(s,fields)
            v8_panel.validate(s,result)
        for row in result:
            if row["arm"]not in NAMES:
                old=reference[mode,row["arm"]]
                assert all(row[k]==int(old[k])for k in
                    ("valid","views","lost","ok10","ok2","close","miss","distant","sse","r3_hit","r7_hit"))
            if row["arm"]!="compact":
                assert row["ok10"]-result[1]["ok10"]==row["vs_fix"]-row["vs_break"]
            output.append(dict(condition=mode,**row))
    save("exchange_"+s,output)


def queue():
    assert (ROOT/"receipts/joint_motion.exit").read_text().strip()=="0"
    jobs={}
    for s in SCENES:
        files=[f"exchange/{s}/{m}/{f}"for m in MODES for f in ("sealed.json",*(a+".bin"for a in NAMES))]
        jobs["make_"+s]=(set(),"v8_exchange",["build",s],files)
    deps=set(jobs)
    for s in SCENES:
        jobs["score_"+s]=(deps,"v8_exchange",["score",s],[f"results/exchange_{s}.csv"])
    run("exchange",jobs,5)
    save("exchange",[r for s in SCENES for r in read(ROOT/f"results/exchange_{s}.csv")])


if __name__=="__main__":
    os.umask(0o077)
    if not sys.argv[1:]:
        queue()
    else:
        command,s=sys.argv[1:]
        assert s in SCENES
        {"build":build,"score":grade}[command](s)
