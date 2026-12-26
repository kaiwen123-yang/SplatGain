"""Second study of the map resolution, with all original TUM write and query times."""
import os
import sys
from pathlib import Path
from unittest.mock import patch
from experiments import v3x_clock as controller

ARMS = ("fusion","photo3","once4","photo4","net4","photo5","go")
original = controller.command
PUB = Path(__file__).resolve().parents[1]/"results/v3z"


def command(s,name,d):
    spec,cwd,env = original(s,name,d)
    if name not in ("go","fusion"):
        assert spec[3]=="experiments.v3x_clock_worker"
        spec[3] = "experiments.v3z_cost_worker"
    return spec,cwd,env


def verify():
    import torch
    import cv2
    from experiments import v3x_clock_verify as check
    torch.set_num_threads(1)
    cv2.setNumThreads(1)
    torch.cuda.set_per_process_memory_fraction(.065)
    with patch.multiple(check,ARMS=ARMS,PUB=PUB):
        check.collect()
    table = controller.read(PUB/"clock_spacing_per_field.csv")
    assert len(table)==84
    for s in controller.SCENES:
        keys = [q for q in table if q["scene"]==s]
        assert len({(q["sensor"],q["track"],q["views"],q["valid"]) for q in keys})==1
        assert len({q["points"] for q in keys if q["arm"] in ("once4","photo4","net4")})==1
        assert len({q["ok10_pct"] for q in keys if q["arm"] in ("once4","photo4")})==1
        for q in keys:
            if q["arm"] not in ("go","fusion"):
                assert int(q["output_bytes"])==72+16*int(q["points"])
    total = sum(int(q["writes"]) for q in table if q["arm"]=="go" and q["round"]=="0")
    assert total==399
    print("complete",len(table),total,flush=True)


if __name__=="__main__":
    assert controller.BENCH.name=="spacing"
    if sys.argv[1]=="run":
        with patch.multiple(controller,ARMS=ARMS,command=command,PUB=PUB):
            controller.bench()
    elif sys.argv[1]=="verify":
        verify()
    else:
        raise ValueError("unknown mode")
