"""Commit all development overlays before comparing any, including matched controls."""
from concurrent.futures import ThreadPoolExecutor
from itertools import islice
import json
import os
from pathlib import Path
import subprocess
import sys
import torch

from experiments.v10_protocol import (SEEDS,KINDS,DEV,LAPS,write_table,record,seal,verify,
                                      run_root,check_code)
from experiments.v10_maps import (split,denser,layers,render,library,measure,queries,
                                 held_views,write_file,init,read)
from experiments.v10_fit import model_at
from experiments.v9_partition_maps import selected,for_count
from splatgain.v9_partition import pack,partition,decide
from splatgain.v10_pairs import packet

CONTROLS=("mute","reverse","fixed","wrong","equal","no_adjust")
ARMS=("analytic",*(f"{k}_{seed}" for seed in SEEDS for k in (*KINDS,*CONTROLS)))
SPLIT=tuple((s,)for s in LAPS)+(tuple(s for s in DEV if s not in LAPS),)


def original(root,s):
    assert s in DEV
    parent=root/("B" if s in LAPS else "A")
    return (parent/s/"base.bin").read_bytes()


def choices(buf,nets):
    p=pack(buf)
    direct=decide(partition(p["initial"],p["valid"]),p)
    yield "analytic",direct,direct
    for seed in SEEDS:
        for kind in KINDS:
            model=nets[seed,kind]
            with torch.autocast("cuda",dtype=torch.bfloat16):
                answer=model(p)[-1]
            act=decide(answer,p)
            if kind=="joint":
                reference=act
                for variant in CONTROLS:
                    if variant=="equal":
                        v=for_count(direct,int((act[0]>0).sum()))
                    elif variant in ("fixed","wrong","no_adjust"):
                        v=decide(answer,p,variant="zero" if variant=="fixed" else variant)
                    else:
                        with torch.autocast("cuda",dtype=torch.bfloat16):
                            alternative=model(p,variant)[-1]
                        v=decide(alternative,p)
                    yield f"{variant}_{seed}",v,reference
            yield f"{kind}_{seed}",act,reference


@torch.no_grad()
def scene_maps(root,s,nets,folder):
    folder.mkdir()
    src,_=split(s)
    if s in LAPS:
        src=denser(s,src)
    raw=original(root,s)
    base=tuple(g for g,_ in layers(raw))
    buf,details=packet(src,render(base,*src[:3],library()))
    rows=[]
    for name,ans,ref in choices(buf,nets):
        payload,info=selected(buf,ans)
        write_file(folder,name,payload)
        changed=ref[0]!=ans[0]
        turn=(ref[0]>1)&(ans[0]>1)&(ref[1]!=ans[1])
        rows.append(dict(scene=s,arm=name,**info,changed=int(changed.sum()),
                         changed_or_rotated=int((changed|turn).sum())))
    assert {r["arm"]for r in rows}==set(ARMS) and len(rows)==len(ARMS)
    if s in LAPS:
        assert (folder/"analytic.bin").read_bytes()==(root/"B"/s/"projected.bin").read_bytes()
    seal(folder,dict(scene=s,sites=details["sites"]))
    print("sealed",s,len(rows),flush=True)
    return rows


def deliver(root):
    from experiments.v10_queue import checked
    init()
    for name in ("A","B"):
        checked(root,name)
    target=root/"Maps"
    target.mkdir()
    nets={(seed,k):model_at(root/f"E{seed}"/k,k,seed) for seed in SEEDS for k in KINDS}
    rows=[]
    for s in (*LAPS,*(x for x in DEV if x not in LAPS)):
        rows.extend(scene_maps(root,s,nets,target/s))
    write_table(target/"writes.csv",rows)


def read_one(root,s,cnn,limit=None):
    maps=root/"Maps"/s
    assert verify(maps)["scene"]==s
    payloads={k:(maps/(k+".bin")).read_bytes()for k in ARMS}
    ref=original(root,s)
    known=read(root/("B" if s in LAPS else "A")/(s+".csv"))
    rows=[]
    for subset in ("held","query"):
        it=held_views(split(s)[1]) if subset=="held" else queries(s)
        records=measure({"base":ref},payloads,islice(it,limit),
                        dict(task="E",scene=s,subset=subset),cnn)
        if limit is None:
            for row in records:
                if row["arm"]!="base" and not (s in LAPS and row["arm"]=="analytic"):
                    continue
                arm="base" if row["arm"]=="base" else "projected"
                match,=[r for r in known if r["arm"]==arm and r["reader"]==row["reader"] and r["subset"]==subset]
                assert all(int(match[k])==row[k]for k in ("valid","views","ok10","ok2","r3_hit","r7_hit","close","miss","sse"))
        print("read",s,subset,len(records),records[0]["views"],flush=True)
        rows+=records
    return rows


def grade(root):
    target=root/"Read"
    target.mkdir()
    def run(j):
        with (target/f"part{j}.log").open("xb")as f:
            subprocess.run([sys.executable,"-B","-m","experiments.v10_deliver",str(j)],
                           stdout=f,stderr=subprocess.STDOUT,check=True)
    with ThreadPoolExecutor(max_workers=4)as pool:
        list(pool.map(run,range(len(SPLIT))))
    table=[r for s in DEV for r in read(target/(s+".csv"))]
    assert len(table)==len(DEV)*4*(len(ARMS)+1)
    write_table(target/"quality.csv",table)


if __name__=="__main__":
    from experiments.v3o_controls import metric
    from experiments.v10_queue import checked
    if not __debug__:
        raise RuntimeError("enable assertions")
    root=run_root()
    check_code(root)
    checked(root,"Maps")
    init()
    cnn=metric()
    for s in SPLIT[int(sys.argv[1])]:
        out=read_one(root,s,cnn)
        write_table(root/"Read"/(s+".csv"),out)
