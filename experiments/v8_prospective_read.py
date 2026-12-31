"""The post-registration reader. Verify exact signed maps and program sources before opening any query."""
from contextlib import contextmanager
import hashlib
import itertools
import json
import os
from pathlib import Path
import re
import subprocess
import sys
from unittest.mock import patch

import torch
from experiments import v7_unseal,v8_panel
from experiments.v4_controls import save
from experiments.v4_sources import read
from experiments.v4_queue import ROOT,CODE,run,atomic,sha
from experiments.v5_score import geometry
from experiments.v8_store import parts,gpu,init,reopen
from experiments.v8_prospective import SCENES,STUDY,folder
from experiments.v8_prospective_input import get,INPUT,reference_input
from experiments.v8_prospective_maps import HOME,GO,ARMS,manifest,artifact
from experiments.v8_ray_compare import READS,library,frozen_output,counts
from splatgain.v3.tum import pairs,poses
from splatgain.v3x_compact import unpack

PUBLIC=STUDY/"scoring"
POLICY="3027fff8896682bcabdc532859c7295abb7a57a1"
TABLES=("data","input","detail","control","manifest","programs")
MODS=("v8_prospective","v8_prospective_input","v8_prospective_maps","v8_prospective_read",
      "v8_ray_compare","v8_panel","v7_unseal","v7_external","v5_score","v8_residual_map","v8_residual_train")
SOURCE=tuple("experiments/"+s+".py"for s in MODS)+tuple("src/splatgain/"+k for k in (
    "v8_residual.py","v8_bound.py","v8_condition.py","v8_rendered.py","v8_adjoint.py",
    "v8_clear.py","v8_ray_depth.py","native/v8_ray_depth.cu","v3/tum.py"))


def git(*args):
    return subprocess.check_output(["git",*args],cwd=CODE)


def programs():
    from experiments.v8_native import verify
    items=[dict(source=f,sha256=sha(CODE/f))for f in SOURCE]
    items.extend(dict(source="compact_native/"+name,sha256=h)for name,h in sorted(verify().items()))
    return items


def evidence(commit):
    assert re.fullmatch(r"[0-9a-f]{40}",commit)
    git("merge-base","--is-ancestor",POLICY,commit)
    git("merge-base","--is-ancestor",commit,"HEAD")
    result={}
    for name in TABLES:
        table="prospective_"+name+".csv"
        content=git("show",commit+":results/v8/"+table)
        assert (ROOT/"results"/table).read_bytes()==content
        result[name]=hashlib.sha256(content).hexdigest()
    for f in SOURCE:
        assert git("show",commit+":"+f)==(CODE/f).read_bytes(),f
    assert programs()==read(ROOT/"results/prospective_programs.csv")
    return dict(commit=commit,registration=POLICY,files=result)


def confirm(commit):
    gate=evidence(commit)
    assert all((ROOT/"receipts"/(n+".exit")).read_text().strip()=="0"
               for n in ("source_resume","transfer_input","transfer_maps"))
    expected=read(ROOT/"results/prospective_manifest.csv")
    actual=[{k:str(x)for k,x in r.items()}for r in manifest()]
    assert actual==expected and {r["scene"]for r in expected}==set(SCENES)
    assert [{k:str(x)for k,x in get(s).items()}for s in SCENES]==read(ROOT/"results/prospective_input.csv")
    control=[{k:str(x)for k,x in json.loads((GO/"runs"/s/"receipt.json").read_text()).items()}
             for s in SCENES if get(s)["valid"]]
    assert control==read(ROOT/"results/prospective_control.csv")
    for s in SCENES:
        if not get(s)["valid"]:
            continue
        f=GO/"runs"/s
        assert sha(f/"stdout.log")==json.loads((f/"receipt.json").read_text())["log"]
    opened=PUBLIC/"opened.json"
    if opened.exists():
        assert json.loads(opened.read_text())==gate
    else:
        PUBLIC.mkdir(parents=True,exist_ok=True)
        atomic(opened,gate)
    print("verified pre-query manifest",commit,len(actual),flush=True)


@contextmanager
def public_stream():
    with patch.multiple(v7_unseal,HERE=STUDY,DEST=PUBLIC,folder=folder,source=reference_input), \
         patch.object(v8_panel,"probes",v7_unseal.probes):
        yield


def anchor_available(s):
    clock=pairs(folder(s))[0]
    reference=poses(folder(s),[r[0]for r in clock])
    table=read(INPUT/s/"tracker/mav0/rgb0/data.csv")
    return any(clock[int(Path(r["filename"]).stem)][0]in reference for r in table)


def alternative(s,fields,primary):
    from collections import Counter
    fn=library()
    records=[]
    for label,cloud,mode in fields:
        if label not in ("odds_11","go"):
            continue
        totals=[Counter()for k in READS]
        error=torch.zeros((),device="cuda",dtype=torch.double)
        queries=iter(v7_unseal.probes(s))
        while True:
            selected=list(itertools.islice(queries,4))
            if not selected:
                break
            ctx=geometry(selected)
            z,rgb,_=frozen_output(cloud,ctx,fn)
            assert torch.isfinite(z).all()and ((z>0)==(z[...,:1]>0)).all()
            error+=(rgb.float()-ctx[2].float()).square().sum(dtype=torch.double)
            for v,row in zip(totals,counts(z,ctx),strict=True):
                v.update(row)
        original,=[r for r in primary if r["arm"]==label]
        assert int(error)==original["sse"]
        for name,total in zip(READS,totals,strict=True):
            item={k:int(v)for k,v in total.items()}
            assert item["miss"]==original["miss"] and item["valid"]==original["valid"]
            assert item["ok10"]-original["ok10"]==item["gain"]-item["harm"]
            if name=="expected":
                for k in ("ok10","ok2","miss","close","distant","r3_hit","r7_hit","edge10"):
                    assert item[k]==original[k]
            records.append(dict(scene=s,arm=label,method=name,**item))
    return records


@torch.inference_mode()
def score(s,commit):
    assert s in SCENES and json.loads((PUBLIC/"opened.json").read_text())==evidence(commit)
    record=get(s)
    dest=PUBLIC/(s+".json")
    assert not dest.exists()
    status=dict(scene=s,planned=record["planned"],writes=record["writes"],complete=record["complete"],
                queries=record["queries"],lost="",hash="",go=0,read=0,reason="")
    if not record["valid"]or not anchor_available(s):
        status["reason"]="tracking"if not record["valid"]else"anchor"
        atomic(dest,dict(status=status,primary=[],alternative=[]))
        return
    from experiments.v3h_render import scene as load_scene
    init()
    (PUBLIC/"results").mkdir(exist_ok=True)
    ledger={q["arm"]:q for q in read(ROOT/"results/prospective_manifest.csv")if q["scene"]==s}
    start=INPUT/s/"seed.sg16"
    assert sha(start)==ledger["compact"]["field"]
    maps=[("compact",(gpu(unpack(start.read_bytes())),),"standard")]
    for name,buf in reopen(HOME/s,ARMS):
        assert hashlib.sha256(buf).hexdigest()==ledger[name]["field"]
        maps.append((name,tuple(gpu(v)for v in parts(buf)),"mix_rgb"))
    go=artifact(s)
    if go:
        assert sha(go)==ledger["go"]["field"]
        maps.append(("go",load_scene(go),"standard"))
    status["go"]=int(go is not None)
    with public_stream():
        primary=v8_panel.score(s,maps)
        qfile=PUBLIC/"results"/(s+".json")
        before=sha(qfile)
        q=json.loads(qfile.read_text())
        assert q["queries"]==record["queries"] and q["scene"]==s
        assert all(row["views"]==q["queries"] and row["lost"]==q["lost"]for row in primary)
        assert all(row["ok10"]-primary[1]["ok10"]==row["vs_fix"]-row["vs_break"]for row in primary[1:])
        options=alternative(s,maps,primary)
        assert before==sha(qfile)
    status.update(lost=q["lost"],hash=q["hash"],read=1)
    atomic(dest,dict(status=status,primary=primary,alternative=options))


def queue(commit):
    confirm(commit)
    jobs={s:(set(),"v8_prospective_read",["score",s,commit],[f"prospective/scoring/{s}.json"])for s in SCENES}
    run("transfer_score",jobs,3)
    records=[json.loads((PUBLIC/(s+".json")).read_text())for s in SCENES]
    save("prospective_query",[r["status"]for r in records])
    for name,key in (("score","primary"),("depth","alternative")):
        save("prospective_"+name,[row for r in records for row in r[key]])


if __name__=="__main__":
    os.umask(0o077)
    if not __debug__:
        raise RuntimeError("enable assertions")
    if sys.argv[1:]==["programs"]:
        save("prospective_programs",programs())
    elif sys.argv[1]=="open"and len(sys.argv)==3:
        queue(sys.argv[2])
    elif sys.argv[1]=="score"and len(sys.argv)==4:
        score(sys.argv[2],sys.argv[3])
    else:
        raise ValueError("expected programs or the signed manifest commit")
