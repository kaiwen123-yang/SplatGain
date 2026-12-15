"""Paired footprint-preserving replays for three full-resolution addition budgets."""
import argparse
import json
from pathlib import Path

import numpy as np

from s1_hires import (ROOT, CLIPS, Sequence, KEYS, Tiled, evaluate, load_field,
                       summarize, transitions)

BUDGETS = ("48","768","3072")


def score_clip(name, root, folders, ref, backend):
    seq = Sequence(root/CLIPS[name]/"sequence.json",stride=1)
    if seq.sha!=ref["manifest"]:
        raise AssertionError("manifest changed")
    bases, records = {}, {}
    for budget,folder in folders.items():
        record = json.loads((folder/name/"record.json").read_text(encoding="utf8"))
        if (record["inputs"]!=ref["inputs"] or record["factor"]!=ref["factor"]
                or record["manifest"]!=seq.sha or record["origin"]!=ref["origin"]):
            raise AssertionError("paired inputs changed")
        with np.load(folder/name/"final.npz",allow_pickle=False) as data:
            if ("max_additions" not in data and budget!="48") or (
                    "max_additions" in data and int(data["max_additions"])!=int(budget)):
                raise AssertionError("snapshot addition budget differs")
            final = {k:data[k] for k in KEYS}
        bases[budget] = load_field(None,final,record["events"][-1],None)
        records[budget] = {k:record[k] for k in ("events","points","state","load_ms","update_ms",
                                                 "prep_ms","freeze_ms")}
        records[budget].update(prefix=[],final=[])
    origin = np.array(ref["origin"])
    for i,query in enumerate(seq.scoring()):
        end = 3*(i+1)
        if sum(float(f["timestamp"])<query.time for f in seq.maps)!=end:
            raise ValueError("wrong split")
        T = query.pose.copy()
        T[:3,3] = origin+ref["factor"]*(T[:3,3]-origin)
        sequence = BUDGETS[i%3:]+BUDGETS[:i%3]
        for stage in (("prefix","final") if i%2==0 else ("final","prefix")):
            scores, depths = {}, {}
            for k in sequence:
                data = records[k]
                if stage=="prefix" and end<len(seq.maps):
                    field = load_field(folders[k]/name,bases[k],data["events"][end-1],end)
                else:
                    field = bases[k]
                image,_,time = backend(field,query.K,T,query.size)
                scores[k],depths[k] = evaluate(query,image,time,len(field["ids"]))
                del image
            previous = ref[stage]["views"][i]
            if (any(scores["48"][key]!=previous[key] for key in ("query","query_hash","counts","regions"))
                    or abs(scores["48"]["sse"]-previous["sse"])>1.e-7):
                raise AssertionError("historical control changed")
            for k,v in scores.items():
                v["from48"] = {str(cm):transitions(depths["48"],depths[k],query.depth,cm/100).tolist()
                                for cm in (10,5)}
                records[k][stage].append(v)
    for budget, item in records.items():
        for stage in ("prefix","final"):
            views = item[stage]
            report = summarize(views)
            report["from48"] = {cm:np.sum([r["from48"][cm] for r in views],0).tolist() for cm in ("10","5")}
            item[stage] = report
            print(name,budget,stage,report["counts"]["10"],round(report["psnr_db"],3),flush=True)
    return dict(manifest=seq.sha,inputs=ref["inputs"],scale=ref["factor"],budgets=records)


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root",type=Path,default=ROOT/"work")
    parser.add_argument("--baseline",type=Path,required=True)
    parser.add_argument("--folder",type=Path,required=True)
    parser.add_argument("--output",type=Path,required=True)
    args = parser.parse_args()
    if args.output.exists():
        parser.error("choose a fresh output")
    renderer = Tiled("cuda")
    control = json.loads((ROOT/"results/s1/hires.json").read_text(encoding="utf8"))
    paths = {k:args.baseline if k=="48" else args.folder/k for k in BUDGETS}
    result = dict(scope="Same 640x480 input, capacity ablation. Later associations and candidates may differ.",
                  order=["near","correct","far","miss"], from48="rows 48, columns tested budget",
                  clips={k:score_clip(k,args.root,paths,control["clips"][k],renderer) for k in CLIPS})
    args.output.parent.mkdir(parents=True,exist_ok=True)
    with args.output.open("x",encoding="utf8",newline="") as f:
        json.dump(result,f,allow_nan=False,separators=(",",":"))
        f.write("\n")
