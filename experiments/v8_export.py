"""Export the fixed joint seed 11 from public TUM training only. No optimizer or maps."""
import json
import os
import numpy as np
import torch
from experiments.v4_queue import ROOT, sha
from experiments.v4_controls import save
from experiments.v8_data import TRAIN, DIAGNOSTIC, V7
from splatgain.v8_rendered import RenderedEditor
from splatgain.v8_weights import load_weights


FILENAME = "SplatGain-v8-joint11.npz"
EXPECTED = ("2_xyz","2_desk","3_long_office_household")


def check(folder):
    for name in TRAIN+DIAGNOSTIC:
        s = EXPECTED[int(name[3])]
        record = json.loads((V7/"inputs"/name/"seal.json").read_text())
        assert record["scene"] == s and record["count"] == 12
        assert set(record["files"]) == {"poses.npz","write.npz","target.npz","seed.sg16","mapper.json"}
    for stage, step in (("ray_learn",1440),("refit",480)):
        path = ROOT/stage/"joint"/"11"
        q = json.loads((path/"verified.json").read_text())
        assert q["kind"]=="joint" and q["seed"]==11 and q["step"]==step and q["params"]>42_000_000
        assert sha(path/"model.pt")==q["net"]
        group=json.loads((ROOT/"receipts"/(stage+".json")).read_text())
        assert len(group["done"])==12 and not group["failed"]
        key = stage+"_11_joint.json"
        receipt = json.loads((ROOT/"receipts"/key).read_text())
        assert receipt["outputs"][f"{stage}/joint/11/model.pt"]==q["net"]
        assert sha(ROOT/"receipts"/key)==group["done"]["11_joint"]
    assert path == ROOT/"refit/joint/11" and q["params"] == 42611050
    tensors = torch.load(path/"model.pt",map_location="cpu",weights_only=True)
    source = sha(path/"model.pt")
    arrays = {k:t.detach().cpu().numpy() for k,t in tensors.items()}
    assert all(a.dtype==np.float32 and np.isfinite(a).all()for a in arrays.values())
    assert sum(a.size for a in arrays.values()) == 42611050
    file = folder/FILENAME
    if not file.exists():
        folder.mkdir(parents=True,exist_ok=True)
        with file.with_suffix(".part").open("xb") as stream:
            np.savez(stream,**arrays)
        file.with_suffix(".part").replace(file)
    digest = sha(file)
    with torch.device("meta"):
        model=RenderedEditor("joint")
    load_weights(model,file,digest)
    assert all(torch.equal(v,tensors[k])for k,v in model.state_dict().items())
    return dict(model="joint",seed=11,parameters=42611050,arrays=len(arrays),size=file.stat().st_size,
                file=FILENAME,sha256=digest,source=source,pretrain=1440,scene_steps=480)


if __name__=="__main__":
    os.umask(0o077)
    torch.set_num_threads(2)
    row=check(ROOT/"release")
    save("inference",[row])
    print(row,flush=True)
