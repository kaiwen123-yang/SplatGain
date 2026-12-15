"""Factor map sampling and footprint width on the same frozen terminal maps."""
import argparse
import json
from pathlib import Path

import numpy as np
from s1_hires import ROOT,CLIPS,KEYS,Sequence,Tiled,load_field,evaluate,summarize


def width_only(field, factor):
    # Do not alter the original map or run a single additional optimization step.
    return dict(field,log_scale=field["log_scale"].astype(float)+np.log(factor))


def run(args):
    out = {}
    backend = Tiled("cuda")
    main = ROOT/"results/s1"
    a = json.loads((main/"density.json").read_text())["clips"]
    b = json.loads((main/"lattice/fixed3072.json").read_text())["clips"]
    for name,sub in CLIPS.items():
        seq = Sequence(args.work/sub/"sequence.json",1)
        maps,ref = {},{}
        for source,folder,item in [("dense",args.dense,a[name]["budgets"]["3072"]),
                                   ("coarse",args.coarse,b[name])]:
            with np.load(folder/name/"final.npz",allow_pickle=False) as data:
                field = {key:data[key] for key in KEYS}
            maps[source] = load_field(None,field,item["events"][-1],None)
            ref[source] = item["final"]["views"]
        maps.update(dense_wide=width_only(maps["dense"],4.),
                    coarse_narrow=width_only(maps["coarse"],.25))
        results = {k:[] for k in maps}
        origin = np.array(b[name]["origin"])
        for i,q in enumerate(seq.scoring()):
            pose = q.pose.copy()
            pose[:3,3] = origin+b[name]["factor"]*(pose[:3,3]-origin)
            for k,field in maps.items():
                img,_,stats = backend(field,q.K,pose,q.size)
                row,_ = evaluate(q,img,stats,len(field["ids"]))
                if k in ref and (row["counts"]!=ref[k][i]["counts"] or
                                 row["query_hash"]!=ref[k][i]["query_hash"]):
                    raise AssertionError("factual readout changed")
                results[k].append(row)
        out[name] = {k:summarize(rows) for k,rows in results.items()}
        print(name,{k:[round(v["counts"]["10"][1]*100/v["valid"],2),
                       round(v["psnr_db"],2)] for k,v in out[name].items()},flush=True)
    return dict(scope="Two fixed maps at quota 3072, vary all axes in renderer only",clips=out)


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--work",type=Path,default=ROOT/"work")
    parser.add_argument("--dense",type=Path,required=True)
    parser.add_argument("--coarse",type=Path,required=True)
    parser.add_argument("--output",type=Path,required=True)
    args = parser.parse_args()
    if args.output.exists():
        parser.error("choose a fresh output")
    result = run(args)
    args.output.parent.mkdir(exist_ok=True,parents=True)
    with args.output.open("x",encoding="utf8",newline="") as f:
        json.dump(result,f,allow_nan=False,separators=(",",":"))
        f.write("\n")
