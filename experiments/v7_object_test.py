"""Two-phase object study. Freeze all maps, verify the published IDs, then open the evaluation set."""
import json
import os
import re
import sys
import subprocess
import hashlib
from pathlib import Path
import torch
from experiments import v7_object_maps as jobs,v7_scanbank as bank,v7_fullref as full
from experiments.v7_map import ROOT,sha,setup,run,read,emit,atomic
from experiments.v7_inner import assess,probes,query_stream,clouds
from experiments.v7_inner_check import validate_scores
from experiments.v5_summary import verify_group
from experiments.v7_protocol import ORDER,PLACE,HELD,SEEDS,arms,EXTERNAL

OUTPUT=ROOT/"results"
CODE=Path(__file__).resolve().parents[1]
REGISTRY=("registered_fields","registered_weights","registered_sources","registered_costs")
DEPENDS=(*jobs.FILES,"experiments/v7_object_test.py","experiments/v5_score.py","experiments/v7_seams.py",
        "experiments/v3h_render.py","experiments/v3w_quality.py","src/splatgain/v3af_shape.py",
        "experiments/v7_collection.py","experiments/v7_fullref.py","experiments/v3l_score.py",
        "experiments/v7_trace.py","experiments/v7_assay.py")
INDEX_INPUT=("object_held_inputs","object_held_features","object_held_external","object_held_full","radiometry",
             "windows_held","collection","collection_missing","inference")


def source_tables():
    return [{"file":p.replace("/","__"),"sha256":sha(CODE/p)}for p in DEPENDS]+[
        {"file":f"results__v7__{p}.csv","sha256":sha(OUTPUT/(p+".csv"))}for p in INDEX_INPUT]


def go(s,tag):
    assert s in HELD and tag in EXTERNAL
    name="object_held_external"if tag=="go160"else "object_held_full"
    row,=[r for r in read(OUTPUT/(name+".csv"))if r["scene"]==s]
    path=(bank if tag=="go160"else full).artifact(s)
    assert row["valid"]==row["exact"]=="1"and row["writes"]==row["paired"]=="18"
    assert path and sha(path)==row["field"]
    return path,dict(scene=s,arm=tag,field=row["field"],model=row["mapper"],points=int(row["points"]),
             size=path.stat().st_size,source=row["sensor"],elapsed=0.,opening=0,possible=0,shrunk=0,solid=0)


def inventory():
    weights={}
    for stage in jobs.STAGES:
        group=jobs.group("evaluation",stage)
        verify_group(ROOT,group,len(HELD))
        weights[stage]=jobs.check_point(stage)
    rows=[]
    measures=[]
    network=[]
    for s in HELD:
        meta=bank.data.verify(s)
        item,=[r for r in read(OUTPUT/"object_held_inputs.csv")if r["scene"]==s]
        assert all(item[k]==str(v)for k,v in meta.items())
        assert jobs.manifest(s)["source"]==sha(bank.HERE/"inputs"/s/"seal.json")
        for stage in jobs.STAGES:
            _,table,timing=jobs.validate(s,"evaluation",stage,weights[stage])
            rows.extend(table)
            measures.extend(timing)
        for tag in EXTERNAL:
            path,r=go(s,tag)
            from experiments.v3h_render import numbers
            assert numbers(path).shape==(r["points"],62)
            rows.append(r)
        assert tuple(q["arm"]for q in rows if q["scene"]==s)==arms()
    for stage,tables in weights.items():
        for k,h in tables.items():
            family,j=stage.split("_")
            network.append(dict(family=family,seed=int(j),kind=k,sha256=h))
    assert len(network)==len({t["sha256"]for t in network})==63
    assert len(rows)==len(HELD)*len(arms())==2310 and len(measures)==len(HELD)*204
    return rows,network,source_tables(),measures


def freeze():
    assert not (jobs.DEST/"opened.json").exists()
    for name,table in zip(REGISTRY,inventory(),strict=True):
        emit.save(name,table)
        print(name,sha(OUTPUT/(name+".csv")))


def published(commit):
    if not re.fullmatch(r"[0-9a-f]{40}",commit):
        raise ValueError("provide the complete published registration commit")
    def git(*args):
        return subprocess.check_output(["git",*args],cwd=CODE)
    assert git("rev-parse",commit+"^{commit}").decode().strip()==commit
    git("merge-base","--is-ancestor",commit,"HEAD")
    for p in DEPENDS:
        assert git("show",commit+":"+p)==(CODE/p).read_bytes(),p
    for p in (*INDEX_INPUT,*REGISTRY):
        assert git("show",commit+":results/v7/"+p+".csv")== (OUTPUT/(p+".csv")).read_bytes(),p
    assert read(OUTPUT/"registered_sources.csv")==source_tables()
    return dict(commit=commit,files={k:sha(OUTPUT/(k+".csv"))for k in REGISTRY})


def admit(commit):
    signature=published(commit)
    for label,rows in zip(REGISTRY,inventory(),strict=True):
        current=[{k:str(v)for k,v in r.items()}for r in rows]
        assert current==read(OUTPUT/(label+".csv")),label
    path=jobs.DEST/"opened.json"
    if path.exists():
        assert json.loads(path.read_text())==signature
    else:
        atomic(path,signature)


def committed_fields(s,commit):
    # This is checked before even constructing a query-frame iterator.
    assert s in HELD
    seal=json.loads((jobs.DEST/"opened.json").read_text())
    assert seal==published(commit)
    fields=[t for t in read(OUTPUT/"registered_fields.csv")if t["scene"]==s]
    assert tuple(t["arm"]for t in fields)==arms()
    for item in fields:
        arm=item["arm"]
        if arm in EXTERNAL:
            p,_=go(s,arm)
        else:
            stage,=[stage for stage,names in jobs.STAGES.items()if arm in names]
            p=jobs.DEST/"evaluation"/stage/s/(arm+".sgx")
        assert sha(p)==item["field"]and p.stat().st_size==int(item["size"])
    return fields


def collection(s,split,stages,external=False):
    for stage in stages:
        folder=jobs.DEST/split/stage/s
        records=json.loads((folder/"sealed.json").read_text())
        assert tuple(t["arm"]for t in records)==jobs.STAGES[stage]
        yield from clouds(folder,records)
    if external:
        from experiments.v3h_render import scene
        for tag in EXTERNAL:
            path,metadata=go(s,tag)
            field=scene(path)
            assert len(field[0])==metadata["points"]and all(t.isfinite().all()for t in field[:5])
            yield tag,field


def measure(s,mode,identity):
    setup()
    torch.cuda.set_per_process_memory_fraction(.12)
    if mode=="validation":
        assert s in PLACE and identity in jobs.STAGES and identity!="anchor"
        stages=("anchor",identity)
        views=list(probes(s))
        expected=tuple(a for k in stages for a in jobs.STAGES[k])
        rows=assess(s,views,collection(s,mode,stages))
        prefix="calibration_"+identity.lower()
    else:
        assert mode=="evaluation"and s in HELD
        registered=committed_fields(s,identity)
        folder=bank.STORE/s
        source=json.loads((folder/"manifest.json").read_text())
        bank.data.validate(s,source)
        assert source["split"]=="held"
        expected=arms()
        views=list(query_stream(source))
        rows=assess(s,views,collection(s,mode,jobs.STAGES,external=True))
        assert [t["arm"]for t in registered]==[r["arm"]for r in rows]
        prefix="held_object"
    assert tuple(r["arm"]for r in rows)==expected
    validate_scores([{k:str(v)for k,v in t.items()}for t in rows],(s,),expected)
    emit.save(prefix+"_"+s,rows)


def evaluate(mode,identity):
    if mode=="validation":
        assert identity in jobs.STAGES and identity!="anchor"
        for stage in ("anchor",identity):
            verify_group(ROOT,jobs.group(mode,stage),len(PLACE))
            weights=jobs.check_point(stage)
            for s in PLACE:
                jobs.validate(s,mode,stage,weights)
        prefix="calibration_"+identity.lower()
        scenes=PLACE
        expected=(*jobs.STAGES["anchor"],*jobs.STAGES[identity])
    else:
        assert mode=="evaluation"
        admit(identity)
        prefix="held_object"
        scenes=HELD
        expected=arms()
    tasks={s:(set(),"v7_object_test",["read",s,mode,identity],[f"results/{prefix}_{s}.csv"])for s in scenes}
    run(prefix,tasks,3)
    results=[r for s in scenes for r in read(OUTPUT/f"{prefix}_{s}.csv")]
    validate_scores(results,scenes,expected)
    emit.save(prefix+"_scores",results)


if __name__=="__main__":
    os.umask(0o077)
    torch.set_num_threads(1)
    if sys.argv[1:]==["freeze"]:
        freeze()
    elif sys.argv[1]=="read":
        measure(*sys.argv[2:])
    else:
        evaluate(*sys.argv[1:])
