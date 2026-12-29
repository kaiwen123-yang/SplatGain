"""Check dense intermediate witnesses before and after independent full-map readback."""
import argparse
from pathlib import Path
from statistics import mean
import json
import os
from experiments.v7_results import PUBLIC,read,verify_group,sha
from experiments.v7_compare import SCENES
from experiments.v7_protocol import PLACE
from experiments.v7_inner_check import validate_scores
from experiments.v7_halo_grid import STAGE,ARMS,CASES,EXPAND,GUARD
from experiments.v7_virtual_check import table


def inputs(d,root):
    rows=read(d/"halo_complete.csv")
    assert [q["scene"]for q in rows]==list((*SCENES,*PLACE))
    if root:
        verify_group(root,"halo_complete",8)
    for r in rows:
        s=r["scene"]
        assert int(r["samples"])==int(r["views"])*640*480
        assert int(r["witnessed"])<=int(r["doubled"])<=int(r["eligible"])<=int(r["samples"])
        assert int(r["views"])==(35 if s=="vista"else 17)
        assert int(r["selected"])==int(r["matched"])>0
        if root:
            folder=root/"halo_complete"/s
            assert {k:str(v)for k,v in json.loads((folder/"evidence.json").read_text()).items()}==r
            assert sha(folder/"sensor.pt")==r["sensor"]
    print("halo",*[sum(int(q[k])for q in rows)for k in ("samples","doubled","witnessed","matched")])


def verify(d,root):
    entries=table(read(d/f"{STAGE}_edits.csv"))
    assert len(entries)==len(ARMS)*8
    profiles=table(read(d/f"assay_{STAGE}.csv"))
    assert len(profiles)==(len(ARMS)+4)*4
    trace=read(d/"halo_trace.csv")
    refs={(q["scene"],q["view"],q["radius"]):q for q in read(d/"k_trace.csv")}
    assert len(trace)==len(refs)*len(CASES)
    assert {(t["scene"],t["view"],t["radius"],t["arm"])for t in trace}=={(*k,a)for k in refs for a in CASES}
    if root:
        verify_group(root,STAGE,16)
        verify_group(root,"assay_"+STAGE,4)
        verify_group(root,"halo_trace",4)
        assert trace==[r for s in SCENES for r in read(d/f"halo_trace_{s}.csv")]
        assert entries==table([r for s in (*SCENES,*PLACE)for r in read(d/f"{STAGE}_edits_{s}.csv")])
    for t in trace:
        q=refs[t["scene"],t["view"],t["radius"]]
        assert t["n"]==q["n"]and t["local"]==q["local"]
        a=lambda k:int(t[k])
        assert a("same_band")<=a("same")<=a("one")<=a("two")<=a("center")<=a("local")
        assert a("same_band")<=a("one_band")<=a("one")
    for a in CASES:
        print("proposal",a,*[sum(int(t[k])for t in trace if t["arm"]==a and t["radius"]=="3")
                        for k in ("center","same","one","two","one_band","same_band")])
    model,=[r["weights"]for r in read(d/"aperture_fit_11_models.csv")if r["kind"]=="joint"]
    for tag,scenes in (("direct",SCENES),("inner",PLACE)):
        maps=table(read(d/f"{STAGE}_{tag}_maps.csv"))
        scores=read(d/f"{STAGE}_{tag}.csv")
        index=validate_scores(scores,scenes,ARMS)if tag=="inner"else table(scores)
        old=table(read(d/f"aperture_field_11_{tag}.csv"))
        orig=table(read(d/f"aperture_field_11_{tag}_maps.csv"))
        assert len(maps)==4*len(ARMS)and len(index)==4*(len(ARMS)+int(tag=="direct"))
        for s in scenes:
            if root:
                folder=root/STAGE/tag/"maps"/s
                sealed=json.loads((folder/"sealed.json").read_text())
                assert [q["arm"]for q in sealed]==list(ARMS)
                path=root/STAGE/"direct/results"/f"panel_{s}.csv"if tag=="direct"else d/f"{STAGE}_inner_{s}.csv"
                assert [q for q in scores if q["scene"]==s]==read(path)
                if tag=="direct":
                    assert [q for (n,k),q in profiles.items()if n==s]==[dict(mode="direct",**r)for r in read(d/f"assay_{STAGE}_direct_{s}.csv")]
            for name in ARMS:
                r=index[s,name]
                m=maps[s,name]
                e=entries[s,name]
                assert e["initial"]==orig[s,"candidate"]["field"]and m["points"]==e["points"]
                assert int(m["size"])==int(m["points"])*20+72
                assert 0<=int(e["used"])<=int(e["selected"])
                assert e["model"]==("none"if name.split("_")[0]in ("protected","candidate","geometric","colour","bright","steady")else model)
                if name in ("protected","candidate"):
                    assert m["field"]==orig[s,name]["field"]
                    assert all(r[k]==old[s,name][k]for k in ("sse","ok10","ok2","miss","obj3_hit","obj7_hit"))
                if root:
                    assert sha(folder/(name+".sgx"))==m["field"]
                before=index[s,"protected"if tag=="inner"else "compact"]
                assert r["valid"]==before["valid"]
                assert int(r["ok10"])-int(before["ok10"])==int(r["net"])==int(r["gained"])-int(r["harmed"])
            for name in EXPAND:
                assert len({maps[s,name+"_"+k]["points"]for k in ("growth","vacant","coverage")})==1
            for name in GUARD:
                assert entries[s,name]["used"]==entries[s,name+"_guard"]["used"]
        for a in ARMS:
            def sm(k,x=a):
                return sum(int(index[s,x][k])for s in scenes)
            def avg(k):
                return round(mean(float(index[s,a][k])for s in scenes),6)
            fixed=[]
            if tag=="direct":
                fixed=[sum(int(profiles[s,a][k])for s in scenes)for k in ("r3_shape","r7_shape","r3_center")]
                for r,want in (("3",1214),("7",5870)):
                    assert sum(int(profiles[s,a]["r"+r+"_n"])for s in scenes)==want
            print(tag,a,sm("obj3_hit"),sm("obj7_hit"),*fixed,*[sm(k)-sm(k,"candidate")for k in ("miss","close")],
                  avg("ok10_pct"),avg("ok2_pct"),avg("lpips"))


if __name__=="__main__":
    cli=argparse.ArgumentParser()
    cli.add_argument("--live",action="store_true")
    cli.add_argument("--maps",action="store_true")
    opts=cli.parse_args()
    root=Path(os.environ["SG_RUN"])if opts.live else None
    d=root/"results"if root else PUBLIC
    inputs(d,root)
    if opts.maps:
        verify(d,root)
