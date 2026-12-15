"""Post-hoc control. Factor the blur convention and sampling phase using map frames only."""
import argparse
from dataclasses import replace
import json
from pathlib import Path
import sys
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT),str(ROOT/"src")]
from experiments.s2_evidence import FOLDS,room,Tiled,statistics,Measurement,support,apply,MENU
from experiments.s2_inputs import write,digest


def block(name,work,folder,out,full,aligned):
    rec,seq,frames,epochs = room(work,name)
    with np.load(folder/(name+".npz"),allow_pickle=False) as d:
        a = dict(d)
    if rec["manifest"]!=str(a["manifest"]) or [digest(r) for _,r in epochs]!=a["identities"].tolist():
        raise ValueError("candidate drift")
    samples = [Measurement(f.time,f.K,f.pose,f.depth) for f in frames]
    labels = {"consistent":[],"allpixels":[]}
    max_error = 0.
    for i,(field,region) in enumerate(epochs[:-1]):
        j = 3*i+2
        anchor = frames[j]
        actions = {k:apply(field,np.where(region>=0,kid,0),anchor.pose[:3,:3])
                   for kid,k in enumerate(MENU)}
        paired = {key:[] for key in labels}
        for n in (j+1,j+3):
            view = frames[n]
            raw = seq._read(seq.maps[n],False)
            z = np.rint(1000*np.where((raw.depth>=.12)&(raw.depth<=8.),raw.depth,0.)).astype(np.float32)/1000.
            np.testing.assert_array_equal(view.depth,z[1::4,1::4])
            hi = replace(raw,pose=view.pose,depth=z)
            weight = support(samples[n],samples[n-3:n])[...,-1]
            # Same physical support as the original low-resolution confidence.
            # Broadcast each 4x4 cell's confidence; no refitting of the filter.
            all_weight = weight.repeat(4,0).repeat(4,1)
            actual,small = {},{}
            for key,v in actions.items():
                im = full(v,hi.K,hi.pose,hi.size)[0]
                lo = aligned(v,view.K,view.pose,view.size)[0]
                max_error = max(max_error,float(np.max(np.abs(lo-im[1::4,1::4]))))
                if max_error>1.e-8:
                    raise AssertionError(("unequal rays",max_error,name,n,key))
                actual[key] = im[...,5].copy()
                small[key] = lo[...,5].copy()
            paired["consistent"].append(statistics(view,anchor,weight,small)[1][...,:4])
            paired["allpixels"].append(statistics(hi,anchor,all_weight,actual)[1][...,:4]/16.)
        for k in labels:
            labels[k].append(np.stack(paired[k],1))
    targets = {k:np.array(v,np.float32) for k,v in labels.items()}
    np.savez(out/(name+".npz"),**targets)
    report = dict(max_abs_error=max_error,paired=len(epochs)-1,targets={})
    for k,v in dict(original=a["targets"],**targets).items():
        sums = v.astype(float).sum((0,1,2))*.5
        report["targets"][k] = dict(hash=digest(v),raw=(sums[:,0]-sums[:,1]).tolist(),
                                   joint=(sums[:,2]-sums[:,3]).tolist())
    print(name,max_error,{k:np.round(v["raw"],1) for k,v in report["targets"].items()},flush=True)
    return report


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--work",type=Path,default=ROOT/"work")
    p.add_argument("--features",type=Path,required=True)
    p.add_argument("--folder",type=Path,required=True)
    p.add_argument("--output",type=Path,required=True)
    args = p.parse_args()
    args.folder.mkdir(exist_ok=False,parents=True)
    if args.output.exists():
        p.error("fresh path required")
    full = Tiled("cuda")
    aligned = Tiled("cuda",blur_var=.09/16.)
    d = {k:block(k,args.work,args.features,args.folder,full,aligned) for k in FOLDS}
    write(args.output,dict(order=MENU[1:],scope="No query frames, map-only matched blur and area-normalized labels.",clips=d))
