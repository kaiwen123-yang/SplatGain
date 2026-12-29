"""Common writer/reader split for the eight development sequences. Only public aggregates leave D57."""
import os
import sys
import json
from unittest.mock import patch
import torch
from experiments import v7_contour_field as earlier
from experiments.v7_map import ROOT,run,sha,read,emit
from experiments.v7_aperture_packet import SCENES,VALID,OBJECTS
from experiments.v7_assay import run_panel
from experiments.v5_summary import verify_group


def location(stage,s):
    if s not in OBJECTS:
        raise ValueError("unknown development source")
    return ROOT/stage/("direct"if s in SCENES else "inner")/"maps"/s


def launch(module,stage,arms,build,source,workers=2,parameters=()):
    os.umask(0o077)
    torch.set_num_threads(1)
    if tuple(sys.argv[1:1+len(parameters)])!=parameters:
        raise ValueError("inconsistent stage identifier")
    if sys.argv[1+len(parameters):]:
        action,s=sys.argv[1+len(parameters):]
        assert s in OBJECTS and action in ("build","score")
        if action=="build":
            build(s)
        else:
            with patch.multiple(earlier,STAGE=stage,ARMS=arms):
                earlier.evaluate(s)
        return
    verify_group(ROOT,source,16)
    tasks={"build_"+s:(set(),module,[*parameters,"build",s],[str((location(stage,s)/"sealed.json").relative_to(ROOT)),
                  f"results/{stage}_edits_{s}.csv"])for s in OBJECTS}
    done=set(tasks)
    for s in OBJECTS:
        item=f"{stage}/direct/results/panel_{s}.csv"if s in SCENES else f"results/{stage}_inner_{s}.csv"
        tasks["read_"+s]=(done,module,[*parameters,"score",s],[item])
    run(stage,tasks,workers)
    for name,group in (("direct",SCENES),("inner",VALID)):
        records=[];fields=[]
        for s in group:
            path=location(stage,s)
            items=json.loads((path/"sealed.json").read_text())
            assert [t["arm"]for t in items]==list(arms)
            assert all(sha(path/(t["arm"]+".sgx"))==t["field"]for t in items)
            fields.extend(items)
            src=ROOT/stage/f"direct/results/panel_{s}.csv"if name=="direct"else ROOT/f"results/{stage}_inner_{s}.csv"
            records.extend(read(src))
        emit.save(f"{stage}_{name}",records)
        emit.save(f"{stage}_{name}_maps",fields)
    emit.save(stage+"_edits",[r for s in OBJECTS for r in read(ROOT/f"results/{stage}_edits_{s}.csv")])
    run_panel(stage,("direct",))
