"""Reread every timed artifact with the same external scoring cameras, after timing ends."""
from statistics import mean,median
from pathlib import Path
from unittest.mock import patch
import cv2
import torch
from experiments.v3ab_cost import PUB,ARMS,NATIVE,DEST,SCENES,read,publish,SMOOTH,digest
from experiments.v3ab_verify import compare_to_python
from experiments import v3x_clock_verify as verify
from experiments.eth_audit import compare


def check():
    with patch.multiple(verify,BENCH=DEST,PUB=PUB,ARMS=ARMS):
        verify.collect()
    rows = read(PUB/f"clock_{DEST.name}_per_field.csv")
    parity,poses,host = [],[],[]
    for q in rows:
        a,s = q["arm"],q["scene"]
        if a in NATIVE or a=="python4once":
            label = NATIVE[a][0] if a in NATIVE else "once4"
            prior = read(PUB/"parity_passA.csv")
            ref, = [r for r in prior if r["scene"]==s and r["label"]==label]
            assert all(q[k]==ref[key] for k,key in (("sensor","sensor"),("points","points"),("output_bytes","file_bytes")))
            p = DEST/f"r{q['round']}"/s/a
            score, = read(p/"summary.csv")
            result = compare_to_python(s,label,score)
            parity.append(dict(scene=s,arm=a,repetition=q["round"],map_id=q["map_id"],**result))
        elif a=="go":
            d = DEST/f"r{q['round']}"/s/a
            info = compare(SMOOTH/f"external/{s}/mav0/gt_trajectory.csv",d/"goRun/gt_trajectory.csv-gs.csv")
            assert info["rows"]==int(q["writes"]) and max(info["max_m"],info["max_rad"])<1.e-6
            poses.append(dict(scene=s,repetition=q["round"],**info))
    assert len(parity)==60 and len(poses)==12
    assert sum(int(q["writes"]) for q in rows if q["round"]=="0" and q["arm"]=="go")==399
    for arm in ARMS:
        g = [q for q in rows if q["arm"]==arm]
        assert len(g)==12
        def total(k):
            return sum(median(float(r[k]) for r in g if r["scene"]==s) for s in SCENES)
        host.append(dict(arm=arm,process_s=total("process_s"),cpu_s=total("cpu_s"),
                         prepared_s=total("prepared_s"),rss_sample_bytes=max(int(r["rss_sampled_bytes"]) for r in g),
                         own_MiB=max(float(r["own_sampled_MiB"]) for r in g),
                         least_samples=min(int(r["gpu_samples"]) for r in g),
                         memory_observed=sum(float(r["own_sampled_MiB"])>0 for r in g),
                         shared=sum(int(r["other_contexts"])>0 for r in g)))
    for name,records in (("quality",parity),("poses",poses),("cpu",host)):
        publish(PUB,DEST.name+"_"+name,records)
    # Keep failures on disk and in the audit table.
    assert all(int(q["passes"]) for q in parity)
    print("parity",len(parity),"GOFusion",len(poses),flush=True)


if __name__=="__main__":
    torch.set_num_threads(1)
    cv2.setNumThreads(1)
    torch.cuda.set_per_process_memory_fraction(.06)
    check()
