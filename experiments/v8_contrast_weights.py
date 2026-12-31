"""Rebuild only the new TUM continuation weights in memory. Never export maps or optimizer state."""
import argparse
import json
import os
from pathlib import Path
from unittest.mock import patch
from experiments import v8_public_weights as export

TABLE="contrast_weights"
TAG="iros-v8-contrast-20270101"
KINDS=("signed","absolute","shuffled","bias","plain","outer","pool","no_shape","bias_base")
GROUPS={"contrast_fit":(KINDS,480,42620266)}
CASES=tuple(("contrast_fit",name,n)for name in KINDS for n in export.SEEDS)


def model(key):
    from splatgain.v8_contrast import editor,RULES
    assert key in CASES and RULES==KINDS
    return editor(key[1])


def sources(root):
    for g,k,n in CASES:
        folder=root/g/k/str(n)
        prior=root/"residual_fit/odds"/str(n)
        before=json.loads((prior/"verified.json").read_text())
        current=json.loads((folder/"verified.json").read_text())
        assert before["net"]==current["parent"]==export.digest(prior/"model.pt")
        assert before["kind"]=="odds"and before["seed"]==n
        assert current["params"]==42620266 and current["step"]==480
    legacy=export.entries()
    assert {v["source"] for v in legacy if v["group"]=="residual_fit" and v["kind"]=="odds"}=={
        export.digest(root/"residual_fit/odds"/str(n)/"model.pt")for n in export.SEEDS}


def context():
    return patch.multiple(export,TABLE=TABLE,TAG=TAG,CASES=CASES,GROUPS=GROUPS,model=model)


def entries():
    with context():
        return export.entries()


if __name__=="__main__":
    if not __debug__:
        raise RuntimeError("enable assertions")
    os.umask(0o077)
    p=argparse.ArgumentParser()
    options=p.add_mutually_exclusive_group(required=True)
    options.add_argument("--list",action="store_true")
    options.add_argument("--queue",action="store_true")
    options.add_argument("--manifest",action="store_true")
    options.add_argument("--check",type=Path)
    options.add_argument("--emit")
    args=p.parse_args()
    if args.queue:
        from experiments.v4_queue import ROOT,run
        assert (ROOT/"receipts/contrast_fit.exit").read_text().strip()=="0"
        run("contrast_export",{"manifest":(set(),"v8_contrast_weights",["--manifest"],
                            ["results/"+TABLE+".csv"])},1)
    elif args.manifest:
        root=Path(os.environ["SG_RUN"])
        sources(root)
        with context():
            export.manifest(root)
    elif args.list:
        for row in entries():
            print(row["tag"],row["file"],row["bytes"])
    else:
        with context():
            if args.check:
                export.check(args.check)
            else:
                export.emit(Path(os.environ["SG_RUN"]),args.emit)
