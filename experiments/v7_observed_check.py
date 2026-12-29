"""Paired verification of real-image pose evidence and its calibrated network extension."""
import argparse
import json
import os
from pathlib import Path
from statistics import mean
from experiments.v7_results import PUBLIC,read,sha,verify_group
from experiments.v7_protocol import SEEDS,PLACE
from experiments.v7_compare import SCENES
from experiments.v7_aperture_check import VARIANTS

ACTORS=("joint","pooled","outer","both","no_prior")


def evidence(d,root):
    base={q["scene"]:q for q in read(d/"aperture_data.csv")}
    other={q["scene"]:q for q in read(d/"registration_inputs.csv")if q["group"]=="write"}
    rows=read(d/"observed_packets.csv")
    assert len(rows)==76 and [(q["scene"],q["variant"])for q in rows]==[
          (s,v)for s in (*base,*SCENES)for v in (VARIANTS if s in base else ("real",))]
    if root:
        verify_group(root,"observed_packets",28)
        assert [{k:str(v)for k,v in q.items()}for s in (*base,*SCENES)for q in
           json.loads((root/"observed_packets"/s/"seal.json").read_text())]==rows
    for q in rows:
        s=q["scene"]
        assert q["source"]==(base[s]["rays"]if s in base else other[s]["packet"])
        assert q["split"]==(base[s]["split"]if s in base else "legacy")
        assert int(q["sites"])==int(q["writes"])*96*64
        if q["variant"]=="real":
            assert float(q["before_mm"])==float(q["before_mrad"])==0
        if q["variant"]=="mixed":
            t,=[v for v in rows if v["scene"]==s and v["variant"]=="motion"]
            assert all(q[k]==t[k]for k in ("before_mm","before_mrad","relative_mm","relative_mrad","pairs"))
        if root:
            assert sha(root/"observed_packets"/s/(q["variant"]+".pt"))==q["observed"]
    for split in ("fit","internal","legacy"):
        for v in VARIANTS:
            group=[t for t in rows if t["split"]==split and t["variant"]==v]
            if group:
                print(split,v,*[round(mean(float(t[a+"_"+k])for t in group),5)
                         for a in ("before","direct","relative")for k in ("mm","mrad")])


def fit(d,root,j):
    tag=f"observed_fit_{j}"
    models=read(d/(tag+"_models.csv"))
    evals=read(d/(tag+"_validation.csv"))
    controls=read(d/f"aperture_fit_{j}_models.csv")
    baseline=read(d/f"aperture_fit_{j}_validation.csv")
    assert [q["kind"]for q in models]==list(ACTORS)
    assert len({q["start"]for q in models})==1 and len({q["weights"]for q in models})==5
    assert len(evals)==len(baseline)==60
    if root:
        from experiments.v7_observed_fit import verify
        verify_group(root,tag,5)
    for model in models:
        k=model["kind"]
        assert model["schedule"]==controls[0]["schedule"]and model["steps"]=="3240"and int(model["seed"])==j
        assert int(model["parameters"])==43241015
        group=[q for q in evals if q["kind"]==k]
        assert [(q["scene"],q["variant"])for q in group]==[(s,v)for s in PLACE for v in VARIANTS]
        if root:
            r,data=verify(k,j)
            assert {a:str(b)for a,b in r.items()}==model
            assert [{a:str(b)for a,b in it.items()}for it in data]==group
        for t in group:
            src,=[r for r in baseline if r["kind"]=="joint"and r["scene"]==t["scene"]and r["variant"]==t["variant"]]
            for name,n in (("l",3),("c",4)):
                for i in range(n):
                    def total(q):
                        return sum(int(q[f"{name}{i}{a}"])for a in range(n))
                    assert total(src)==total(t)
            assert 0.<=float(t["brier"])<=2. and int(t["seed"])==j
            assert all(t[a+"_n"]==src[a+"_n"]for a in ("center","side","rear"))
        for variant in VARIANTS:
            sub=[v for v in group if v["variant"]==variant]
            def sm(a):
                return sum(int(t[a])for t in sub)
            def avg(a):
                return mean(float(t[a])for t in sub)
            macro=[]
            for i in range(4):
                n=sum(sm(f"c{i}{a}")for a in range(4))
                if n:
                    macro.append(sm(f"c{i}{i}")/n)
            print(k,variant,round(mean(macro),5),round(10*avg("after_t"),4),round(5*avg("after_r"),4),
                sm("rear_hit"),sm("rear_pred"),sm("side_hit"),sm("center_hit"),round(avg("brier"),5))


if __name__=="__main__":
    cli=argparse.ArgumentParser()
    cli.add_argument("--live",action="store_true")
    cli.add_argument("--seed",type=int,choices=SEEDS)
    opt=cli.parse_args()
    root=Path(os.environ["SG_RUN"])if opt.live else None
    d=root/"results"if root else PUBLIC
    evidence(d,root)
    if opt.seed:
        fit(d,root,opt.seed)
