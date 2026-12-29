"""Reserve incomplete, unsealed result directories before reusing verified task receipts."""
import json
import os
from experiments.v7_map import ROOT,DEVICES,MODES
from experiments.v4_queue import atomic


def retain():
    root=ROOT.resolve(strict=True)
    source=root/"receipts/route_eval.json"
    data=json.loads(source.read_text())
    assert data["failed"] and not (root/"receipts/route_eval_attempt1.json").exists()
    cases={f"map_{m}_{s}":(m,s)for m in MODES for s in DEVICES}
    saved=[]
    for key in data["failed"]:
        if key.startswith("score_"):
            assert data["failed"][key]=="blocked"
            continue
        m,s=cases[key]
        folder=root/"route_eval"/m/"maps"/s
        assert not (root/"receipts"/("route_eval_"+key+".json")).exists()
        if not folder.exists():
            continue
        assert folder.resolve()==folder and folder.is_relative_to(root/"route_eval")
        assert not (folder/"sealed.json").exists()
        assert all(p.is_file()and not p.is_symlink()and p.suffix in (".sgx",".part")for p in folder.iterdir())
        target=root/"unsealed"/"route_eval"/m/s
        assert target.resolve()==target and target.is_relative_to(root/"unsealed") and not target.exists()
        target.parent.mkdir(parents=True,exist_ok=True)
        folder.rename(target)
        saved.append(key)
    atomic(root/"receipts/route_eval_attempt1.json",data)
    print("reserved failed work",saved,"continuing with",len(data["done"]),"completed tasks")


if __name__=="__main__":
    os.umask(0o077)
    retain()
