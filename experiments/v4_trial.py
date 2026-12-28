"""A two-stage trial. Rebuild from source observations before reading any held views."""
from experiments.v4_sources import *
from experiments.v4_controls import save
from experiments.v4_queue import run,atomic
import sys
import time

CASES=(*TUM,*ETH,*SCAN)
ARMS=("base","color","edge","uniform","move","both")


def build(s,tag="isolate"):
    import torch
    from splatgain.v4_evidence import propose,unpack
    torch.set_num_threads(1)
    torch.cuda.set_per_process_memory_fraction(.17)
    preload()
    start=time.monotonic()
    f,ref,c,z,K,T,_=writes(s)
    raw=f.read_bytes()
    g=unpack(raw)
    products=propose(raw,c,z,K,T)
    out=ROOT/"run"/tag/s
    out.mkdir(parents=True,exist_ok=True)
    items=[]
    for arm,b in dict(base=raw,**products).items():
        q=unpack(b)
        assert np.array_equal(g[:,3:11],q[:,3:11])
        if arm in ("edge","uniform","color"):
            assert np.array_equal(g[:,:11],q[:,:11])
        if arm=="move":
            assert np.array_equal(g[:,3:],q[:,3:])
        p=out/(arm+".sg16")
        if arm=="base":
            if not p.exists():
                p.symlink_to(f)
        else:
            p.write_bytes(b)
        assert sha(p)==hashlib.sha256(b).hexdigest()
        items.append(dict(scene=s,arm=arm,field=sha(p),base=sha(f),writes=len(T),
                     changed=int(np.count_nonzero((g!=q).any(1)))))
    assert tuple(q["arm"] for q in items)==ARMS
    print(s,round(time.monotonic()-start,2),torch.cuda.max_memory_allocated(),flush=True)
    atomic(out/"seal.json",items)


def score(s,tag="isolate"):
    from experiments.v4_read import evaluate
    out=ROOT/"run"/tag/s
    items=json.loads((out/"seal.json").read_text())
    rows=evaluate(s,[(r["arm"],out/(r["arm"]+".sg16"),r["field"])for r in items],
                  out/"views",mode="sensor" if s in ETH else "symmetric" if s in TUM else "main")
    baseline=field(s)[1]
    if s in SCAN:
        baseline,=[r for r in read(TABLES/"v3bx/scores.csv") if r["scene"]==s and r["mode"]=="main" and r["arm"]=="au4"]
    for k in ("valid","views","ok10_pct","ok2_pct","psnr","lpips"):
        assert abs(float(rows[0][k])-float(baseline[k]))<2.e-5,(s,k,rows[0][k],baseline[k])
    for a,b in zip(rows,items,strict=True):
        a.update(b)
    save(tag+"_"+s,rows)


def jobs():
    table={}
    for s in CASES:
        name="build_"+s
        table[name]=(set(),"v4_trial",["build",s],["run/isolate/"+s+"/seal.json"])
    first=set(table)
    for s in CASES:
        table["score_"+s]=(first,"v4_trial",["score",s],["results/isolate_"+s+".csv"])
    return table


if __name__=="__main__":
    if len(sys.argv)==1:
        run("isolate",jobs(),4)
    else:
        {"build":build,"score":score}[sys.argv[1]](sys.argv[2])
