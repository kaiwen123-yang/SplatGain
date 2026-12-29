"""Verify sealed fields, equal starting points, seed identity, auxiliary controls and readouts."""
import argparse
import json
import os
from pathlib import Path
from statistics import mean
from experiments.v7_results import PUBLIC,read,sha,verify_group
from experiments.v7_compare import SCENES
from experiments.v7_inner_check import validate_scores
from experiments.v7_virtual_check import table
from experiments.v7_aperture_grid import ARMS,stage,NAMES,SEEDS
from experiments.v7_protocol import PLACE


def packets(d,root):
    rows=read(d/"registration_inputs.csv")
    references=table(read(d/"virtual_map_direct_maps.csv")+read(d/"virtual_inner_maps.csv"))
    if root:
        verify_group(root,"registration_inputs",8)
    assert [(q["scene"],q["group"])for q in rows]==[(s,a)for s in (*SCENES,*PLACE)for a in ("write","middle")]
    for q in rows:
        s=q["scene"]
        ref=references[s,"candidate"]
        assert q["field"]==ref["field"]and q["points"]==ref["points"]
        n=int(q["views"])
        assert n==(36 if s=="vista"else 18)-(q["group"]=="middle")
        assert n*96*64==int(q["sites"])>=int(q["pair"])>0 and 0<=int(q["overflow"])<int(q["sites"])
        if root:
            p=root/"registration_inputs"/s/(q["group"]+".pt")
            assert sha(p)==q["packet"]and p.stat().st_size==int(q["size"])
    print("packets",len(rows))


def check(d,root,j):
    tag=stage(j)
    if root:
        verify_group(root,tag,16)
        verify_group(root,"assay_"+tag,4)
    models={q["kind"]:q["weights"]for q in read(d/f"aperture_fit_{j}_models.csv")}
    assert tuple(models)==NAMES
    edits=table(read(d/(tag+"_edits.csv")))
    assert len(edits)==8*len(ARMS)
    assay=table(read(d/("assay_"+tag+".csv")))
    assert len(assay)==4*(len(ARMS)+4)
    for names,mode in ((SCENES,"direct"),(PLACE,"inner")):
        inner=mode=="inner"
        prefix=tag+"_"+mode
        base="virtual_inner"if inner else "virtual_map_direct"
        originals=table(read(d/(base+"_maps.csv")))
        refs=table(read(d/(base+("_scores"if inner else "")+".csv")))
        maps=table(read(d/(prefix+"_maps.csv")))
        scores=read(d/(prefix+".csv"))
        index=validate_scores(scores,names,ARMS)if inner else table(scores)
        assert len(maps)==4*len(ARMS)and len(index)==4*(len(ARMS)+int(not inner))
        for s in names:
            folder=root/tag/mode/"maps"/s if root else None
            if root:
                sealed=json.loads((folder/"sealed.json").read_text())
                assert [q["arm"]for q in sealed]==list(ARMS)
                assert [maps[s,a]for a in ARMS]==[{k:str(v)for k,v in q.items()}for q in sealed]
                f=d/f"{tag}_inner_{s}.csv"if inner else root/tag/f"direct/results/panel_{s}.csv"
                assert [r for r in scores if r["scene"]==s]==read(f)
                assert [r for r in edits.values()if r["scene"]==s]==read(d/f"{tag}_edits_{s}.csv")
                if not inner:
                    assert [r for r in assay.values()if r["scene"]==s]==[dict(mode="direct",**r)for r in read(d/f"assay_{tag}_direct_{s}.csv")]
            count=int(maps[s,"candidate"]["points"])
            for a in ARMS:
                q=maps[s,a]
                e=edits[s,a]
                r=index[s,a]
                expected="none"if a in ARMS[:4]else models.get(a.split("_")[0],models["joint"])
                assert int(e["seed"])==j and e["model"]==expected
                assert int(q["size"])==72+20*int(q["points"])
                if root:
                    assert sha(folder/(a+".sgx"))==q["field"]
                assert 0<=int(e["usable"])<=int(e["rays"])and int(e["born"])==max(0,int(q["points"])-count)
                assert int(e["reduced"])+int(e["increased"])<=count
                if a.endswith("_guard"):
                    shared=edits[s,a.replace("_guard","_shared")]
                    assert e["rays"]==shared["rays"]and int(e["reduced"])<=int(shared["reduced"])
                if a in ARMS[:2]:
                    assert originals[s,a]["field"]==q["field"]
                    assert all(r[k]==refs[s,a][k]for k in ("ok10","ok2","miss","obj3_hit","obj7_hit","sse"))
                before=index[s,"protected"if inner else "compact"]
                assert all(before[k]==r[k]for k in ("valid","obj3_n","obj7_n","channels","views"))
                assert int(r["ok10"])-int(before["ok10"])==int(r["net"])==int(r["gained"])-int(r["harmed"])
        print(mode,"3 7 fixed3 fixed7 center3 miss close ok10 ok2 lpips")
        for a in ARMS:
            def sm(k,v=a):
                return sum(int(index[s,v][k])for s in names)
            def avg(k):
                return round(mean(float(index[s,a][k])for s in names),5)
            narrow=[]
            if not inner:
                for r,total in ((3,1214),(7,5870)):
                    assert sum(int(assay[s,a][f"r{r}_n"])for s in names)==total
                narrow=[sum(int(assay[s,a][k])for s in names)for k in ("r3_shape","r7_shape","r3_center")]
            print(a,sm("obj3_hit"),sm("obj7_hit"),*narrow,*[sm(k)-sm(k,"candidate")for k in ("miss","close")],
                  *[avg(k)for k in ("ok10_pct","ok2_pct","lpips")])


if __name__=="__main__":
    cli=argparse.ArgumentParser()
    cli.add_argument("--live",action="store_true")
    cli.add_argument("--seed",type=int,choices=SEEDS)
    opts=cli.parse_args()
    root=Path(os.environ["SG_RUN"])if opts.live else None
    d=root/"results"if root else PUBLIC
    packets(d,root)
    if opts.seed:
        check(d,root,opts.seed)
