"""Post-hoc switch based on exposure before and after integrating a three-frame batch."""
import argparse
from hashlib import sha256
import json
from pathlib import Path
import sys
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT),str(ROOT/"src")]
from experiments.s2_inputs import FOLDS
from splatgain.birth import MENU
from splatgain.footprint import balanced


def build(f,b):
    out = []
    if f["manifest"]!=b["manifest"]:
        raise ValueError("different sequence")
    for row,other in zip(f["events"],b["events"],strict=True):
        if row["cohort_hash"]!=other["cohort_hash"]:
            raise ValueError("region mismatch")
        report = other["report"]
        score = balanced(report["pre"],report["post"])
        original = row["choices"]
        choices = {k:original[k] for k in ("wide","geometry_aligned")}
        for k in ("wide",*(f"{model}_{s}" for model in ("coupled","mlp","cross","coupled_mean",
                         "mlp_mean","coupled_both","mlp_both") for s in (11,29,47))):
            v = original[k]
            choices["switch_"+k] = v if score>0 else v.replace("6","0")
            if k=="wide" or k.split("_")[0]=="coupled" and k.count("_")==1:
                choices["backup_"+k] = v if score>0 else original["geometry_aligned"]
            if "mean" not in k and "both" not in k:
                masked = other["choices"]["r25_"+k]
                choices["hybrid_"+k] = v if score>0 else masked
        out.append(dict(row,choices=choices,balance=score))
    return dict(manifest=f["manifest"],events=out)


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output",type=Path,required=True)
    a = p.parse_args()
    folder = ROOT/"results/s3"
    f,b = [(folder/(k+".json")).read_bytes() for k in ("fits","budget")]
    source = [sha256(d).hexdigest() for d in (f,b)]
    fits,budgets = map(json.loads,(f,b))
    if budgets["source"]!=source[0]:
        raise ValueError("different proposal source")
    clips = {k:build(fits["clips"][k],budgets["clips"][k]) for k in FOLDS}
    with a.output.open("x",encoding="utf8",newline="") as stream:
        json.dump(dict(source=source,menu=MENU,clips=clips),stream,allow_nan=False,separators=(",",":"))
        stream.write("\n")
