"""Keep evidence of the first attempt and re-evaluate only missing or source-mismatched diagnostics."""
import json
import os
from experiments.v4_queue import ROOT,CODE,sha,atomic
from experiments.v7_partition_check import PROBES


def separate():
    root=ROOT.resolve(strict=True)
    log=root/"receipts"
    original=log/"ambiguity.json"
    first=json.loads(original.read_text())
    allowed={f"{m}_{s}"for s in PROBES for m in ("direct","prior")}
    assert set(first["done"])|set(first["failed"])==allowed
    assert first["failed"] and (log/"ambiguity.exit").read_text().strip()=="1"
    prior=root/"unsealed"/"ambiguity_attempt1"
    assert prior.resolve()==prior and not prior.exists()
    prior.mkdir(parents=True)
    code=sha(CODE/"experiments/v7_ambiguity.py")
    excluded=[]
    for key,digest in first["done"].items():
        p=log/("ambiguity_"+key+".json")
        assert sha(p)==digest
        data=json.loads(p.read_text())
        assert data["exit"]==0
        if data["inputs"]["source"]==code:
            continue
        result=root/"results"/("ambiguity_"+key+".csv")
        assert data["outputs"]=={str(result.relative_to(root)):sha(result)}
        for item in (p,result):
            assert item.resolve()==item and item.is_file()and item.is_relative_to(root)
            target=prior/item.name
            assert target.resolve()==target and not target.exists()
            item.rename(target)
        excluded.append(key)
    atomic(prior/"first.json",first)
    atomic(prior/"mismatched.json",excluded)
    print("missing",len(first["failed"]),"mismatched",excluded,"reused",len(first["done"])-len(excluded))


if __name__=="__main__":
    os.umask(0o077)
    separate()
