"""Recheck the discrete supervision at all 16 phases, using map packets only."""
from argparse import ArgumentParser
import csv
from pathlib import Path
import sys
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT/"src")]
from experiments.s8_joint import write,ROOMS


def phase_scores(z, truth):
    if z.shape!=truth.shape or z.ndim!=2 or any(i%4 for i in z.shape):
        raise ValueError("matched frames with complete 4x4 blocks required")
    ok = (truth>=.12)&(truth<=8.)&(z>0)
    diff = abs(z-truth.astype(float))
    votes = (ok & (diff<=.05)).astype(np.int32)+(ok & (diff<=.1))
    h,w = z.shape
    return votes.reshape(h//4,4,w//4,4).sum((0,2)).reshape(-1)


def winners(scores):
    return 0 if np.ptp(scores)==0 else int(np.dot(1<<np.arange(len(scores)),scores==max(scores)))


def collect(a,room):
    from experiments.s8_struct_targets import track,bridge,Choice,joint
    with (a.source/"struct_labels.csv").open(encoding="utf8") as f:
        original = {v["frozen"]:v for v in csv.DictReader(f)}
    with np.load(a.packet,allow_pickle=False) as packet:
        dx = dict(zip(packet["frozen"],packet["dx"],strict=True))
    poses = track(joint.inputs(a.work,room))
    render = joint.Tiled(a.device)
    for items,t,code,w,stamp,nominal,_,_ in bridge.windows(a.work,room):
        r = original[stamp]
        if t+1==len(items):
            if int(r["future"]):
                raise ValueError("missing mapped target")
            continue
        if (not np.array_equal(poses[t],nominal) or int(r["step"])!=t
            or int(r["case"])!=code or not bridge.allowed(w).all()):
            raise ValueError("window mismatch")
        target = items[t+1]
        totals = []
        for i in range(4):
            model,_ = w.write(Choice(dx[stamp],i,0.))
            fields = {k:v.numpy() for k,v in vars(model.field).items()}
            image = render(fields,target.K,poses[t+1],target.depth.shape)[0]
            totals.append(phase_scores(image[...,5],target.depth))
        matrix = np.array(totals)
        np.testing.assert_array_equal(matrix[:,5],[int(r[f"score{i}"]) for i in range(4)])
        total = matrix.sum(1)
        phase = [winners(v) for v in matrix.T]
        yield dict(room=room,step=t,case=code,frozen=stamp,sampled=phase[5],full=winners(total),
                   **{f"score{k}":int(v) for k,v in enumerate(total)},
                   **{f"p{k}":m for k,m in enumerate(phase)})


if __name__=="__main__":
    p = ArgumentParser(description=__doc__)
    p.add_argument("--source",type=Path,default=ROOT/"results/s8")
    p.add_argument("--packet",type=Path,required=True)
    p.add_argument("--folder",type=Path,required=True)
    p.add_argument("--work",type=Path,default=ROOT/"work")
    p.add_argument("--device",default="cpu",choices=("cpu","cuda"))
    p.add_argument("rooms",nargs="+",choices=ROOMS)
    args = p.parse_args()
    from experiments.s8_joint import setup
    setup()
    for n in args.rooms:
        result = list(collect(args,n))
        write(args.folder/f"grid_{n}.csv",result)
        print(n,len(result),flush=True)
