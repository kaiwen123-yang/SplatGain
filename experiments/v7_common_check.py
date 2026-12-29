"""Verify equal post-processing, model-specific sources, active write counts and actual map readbacks."""
import argparse
import os
from pathlib import Path
import json
from statistics import mean
from experiments.v7_common_grid import stage,providers,arms,STEPS
from experiments.v7_results import PUBLIC,read,verify_group,sha
from experiments.v7_virtual_check import table
from experiments.v7_inner_check import validate_scores
from experiments.v7_compare import SCENES
from experiments.v7_protocol import PLACE


def check(d,tag,root):
    group=stage(tag)
    names=arms(tag)
    edits=table(read(d/f"{group}_edits.csv"))
    profile=table(read(d/f"assay_{group}.csv"))
    assert len(edits)==8*len(providers(tag))and len(profile)==4*(len(names)+4)
    if root:
        verify_group(root,group,16)
        verify_group(root,"assay_"+group,4)
        assert edits==table([r for s in (*SCENES,*PLACE)for r in read(d/f"{group}_edits_{s}.csv")])
    for mode,scenes in (("direct",SCENES),("inner",PLACE)):
        data=read(d/f"{group}_{mode}.csv")
        scores=table(data)if mode=="direct"else validate_scores(data,scenes,names)
        fields=table(read(d/f"{group}_{mode}_maps.csv"))
        source={p:table(read(d/f"{p}_{mode}_maps.csv"))for p,a in providers(tag).values()}
        assert len(fields)==4*len(names)and len(scores)==4*(len(names)+int(mode=="direct"))
        for scene in scenes:
            if root:
                directory=root/group/mode/"maps"/scene
                saved=json.loads((directory/"sealed.json").read_text())
                assert [fields[scene,k]for k in names]==[{k:str(v)for k,v in r.items()}for r in saved]
                assert all(sha(directory/(r["arm"]+".sgx"))==r["field"]for r in saved)
                path=root/group/f"direct/results/panel_{scene}.csv"if mode=="direct"else d/f"{group}_inner_{scene}.csv"
                assert read(path)==[v for v in data if v["scene"]==scene]
                if mode=="direct":
                    assert [t for (s,k),t in profile.items()if s==scene]==[dict(mode=mode,**t)for t in read(d/f"assay_{group}_direct_{scene}.csv")]
            assert len({edits[scene,a]["writes"]for a in providers(tag)})==1
            for a,(p,k)in providers(tag).items():
                r=edits[scene,a]
                assert r["source"]==source[p][scene,k]["field"]==fields[scene,a+"__source"]["field"]
                assert r["steps"]=="24"and r["passes"]=="8"
                assert r["final"]==fields[scene,a+"__finish"]["field"]
                for phase in STEPS:
                    name=a+"__"+phase
                    f=fields[scene,name]
                    count=int(r["old"])+(0 if phase in("source","open")else int(r["new"]))
                    assert int(f["points"])==count
                    v=scores[scene,name]
                    assert v["valid"]==scores[scene,"protected"]["valid"]
                    assert int(v["net"])==int(v["gained"])-int(v["harmed"])
        for name in names:
            def avg(k):
                return round(mean(float(scores[s,name][k])for s in scenes),6)
            hits=[sum(int(scores[s,name][f"obj{r}_hit"])for s in scenes)for r in (3,7)]
            if mode=="direct":
                for r,n in ((3,1214),(7,5870)):
                    assert sum(int(profile[s,name][f"r{r}_n"])for s in scenes)==n
                    hits.append(sum(int(profile[s,name][f"r{r}_shape"])for s in scenes))
            print(mode,name,*hits,*[avg(k)for k in ("ok10_pct","ok2_pct","miss_pct","close_pct","psnr","ssim","lpips")])


if __name__=="__main__":
    cli=argparse.ArgumentParser()
    cli.add_argument("tag")
    cli.add_argument("--live",action="store_true")
    opt=cli.parse_args()
    root=Path(os.environ["SG_RUN"])if opt.live else None
    check(root/"results"if root else PUBLIC,opt.tag,root)
