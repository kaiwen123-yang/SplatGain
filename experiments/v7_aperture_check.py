"""Offline re-count of the development split, paired optical mechanisms and training endpoints."""
from pathlib import Path
from statistics import mean
import argparse
import json
import os
from experiments.v7_protocol import PLACE,HELD,SEEDS
from experiments.v7_results import PUBLIC,read,sha,verify_group

NAMES=("joint","pooled","outer","both","retained")
VARIANTS=("real","motion","mixed")


def data(d,root):
    records=read(d/"aperture_data.csv")
    inputs={r["scene"]:r for r in read(d/"object_train_features.csv")}
    assert len(records)==24 and {q["scene"]for q in records}==set(inputs)and not set(inputs)&set(HELD)
    if root:
        verify_group(root,"aperture_data",24)
    for q in records:
        s=q["scene"]
        assert q["candidate"]==inputs[s]["candidate_sha"]
        assert q["split"]==("internal"if s in PLACE else "fit")
        n=lambda k:int(q[k])
        assert n("samples")==18*96*64==sum(n(k)for k in ("foreground","rear","unknown","missing"))
        assert 0<=n("near_center")<=min(n("centers"),n("foreground"))
        assert 0<=n("far_side")<=min(n("sides"),n("rear"))
        assert n("over")==n("camera")+n("previous")+n("missing_cell")
        if root:
            p=root/"object_study"/"apertures"/s
            saved=json.loads((p/"seal.json").read_text())
            assert {k:str(v)for k,v in saved.items()}==q
            raw=json.loads((p/"inputs.json").read_text())
            assert set(raw)=={"scene","split","candidate","rays",*VARIANTS}
            assert all(saved[k]==v for k,v in raw.items())
            for k in ("rays",*VARIANTS,"target"):
                assert sha(p/(k+".pt"))==q[k]
    for split in ("fit","internal"):
        rows=[r for r in records if r["split"]==split]
        print(split,len(rows),*[sum(int(t[k])for t in rows)for k in
          ("samples","foreground","rear","unknown","missing","centers","near_center","sides","far_side",
           "complete","over","camera","previous","missing_cell")])


def fit(d,root,seed):
    tag="aperture_fit_"+str(seed)
    models=read(d/(tag+"_models.csv"))
    scores=read(d/(tag+"_validation.csv"))
    assert [r["kind"]for r in models]==list(NAMES)
    assert len(set(q["weights"]for q in models))==5
    assert len({(q["start"],q["schedule"])for q in models})==1
    assert len(scores)==5*4*3
    if root:
        from experiments.v7_aperture_fit import verify
        verify_group(root,tag,5)
    for q in models:
        assert int(q["parameters"])==43021359 and int(q["steps"])==3240 and int(q["seed"])==seed
        k=q["kind"]
        rows=[a for a in scores if a["kind"]==k]
        assert [(r["scene"],r["variant"])for r in rows]==[(s,v)for s in PLACE for v in VARIANTS]
        if root:
            row,report=verify(k,seed)
            def stringify(z):
                return {a:str(b)for a,b in z.items()}
            assert stringify(row)==q and [stringify(t)for t in report]==rows
        for t in rows:
            assert int(t["seed"])==seed
            key=lambda h:int(t[h])
            assert sum(key(f"l{a}1")for a in range(3))==key("rear_pred")
            assert sum(key(f"l1{a}")for a in range(3))==key("rear_n")
            assert key("l11")==key("rear_hit")
            control=next(r for r in scores if r["scene"]==t["scene"]and r["variant"]==t["variant"])
            for code,size in (("c",4),("l",3)):
                for a in range(size):
                    def freq(ref):
                        return sum(int(ref[f"{code}{a}{b}"])for b in range(size))
                    assert freq(t)==freq(control)
        def total(key,variant="real"):
            return sum(int(r[key])for r in rows if r["variant"]==variant)
        ratios=[total(f"c{a}{a}","mixed")/sum(total(f"c{a}{b}","mixed")for b in range(4))for a in range(4)]
        print(k,round(mean(ratios),6),*[round(p,6)for p in ratios],
              *[total(a)for a in ("rear_n","rear_hit","rear_pred","center_hit","side_hit")],
              *[round(mean(float(t[h])for t in rows if t["variant"]=="mixed"),6)
                 for h in ("before_t","after_t","before_r","after_r")])


if __name__=="__main__":
    cli=argparse.ArgumentParser()
    cli.add_argument("--live",action="store_true")
    cli.add_argument("--seed",type=int,choices=SEEDS)
    opts=cli.parse_args()
    root=Path(os.environ["SG_RUN"])if opts.live else None
    folder=root/"results"if root else PUBLIC
    data(folder,root)
    if opts.seed:
        fit(folder,root,opts.seed)
