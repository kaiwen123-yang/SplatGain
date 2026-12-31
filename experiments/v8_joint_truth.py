"""Assess the resulting writing cameras against public mocap. The original estimated camera is not a target."""
import json
import os
from pathlib import Path
import sys

import numpy as np
from experiments.v4_controls import save
from experiments.v4_queue import ROOT,run,sha
from experiments.v4_sources import TUM,read
from experiments.v3ad_sensor import source_folder
from experiments.v8_store import V7
from experiments.v8_camera_diagnostic import align,difference,rms
from experiments.v8_joint_maps import DEST,MODES,NAMES
from splatgain.v3.tum import pairs,poses
from splatgain.v8_deploy import observations

SET=TUM+("2_flowerbouquet","3_structure_texture_far","3_teddy")


def tracks(s):
    assert s in SET
    if s in TUM:
        root=source_folder(s,4)
        name=ROOT/"complete/0/joint"
        index=TUM.index(s)
        d=name/f"{index:04d}/tracker/mav0"
        q=json.loads((name/"session.json").read_text())["records"][index]
        t=observations(d)[0]
    else:
        root=V7/"new_tum/data"/("rgbd_dataset_freiburg"+s)
        home=V7/"fresh/inputs"/s
        q=json.loads((home/"seal.json").read_text())
        d=home/"tracker/mav0"
        from experiments.v7_fast import read_stream
        t=read_stream(d)[3]
    assert q["camera"]==sha(d/"gt_trajectory.csv") and len(t)==q["writes"]
    table=read(d/"rgb0/data.csv")
    ids=[int(Path(r["filename"]).stem)for r in table]
    clock=pairs(root)[0]
    stamps=[clock[i][0]for i in ids]
    reference=poses(root,[item[0]for item in clock])
    assert len(t)==len(ids) and all(i%8==0 for i in ids)and all(
        round(time*1.e9)==int(row["#timestamp [ns]"])for row,time in zip(table,stamps,strict=True))
    return t,stamps,reference


def evaluate(s):
    t,times,ref=tracks(s)
    previous=[i for i in range(0,len(t),2)if times[i]in ref]
    targets=[i for i in range(1,len(t),2)if times[i]in ref and i>previous[0]]
    assert len(previous)>=3 and len(targets)>=1
    anchors=[previous[np.searchsorted(previous,i)-1]for i in targets]
    assert all(a<i for a,i in zip(anchors,targets,strict=True))
    y=np.stack([ref[times[i]]for i in targets])
    older=np.stack([ref[times[i]]for i in previous])
    first=t[previous[0]]@np.linalg.inv(older[0])
    global_rigid,rank=align(older,t[previous])
    local=t[anchors]@np.linalg.inv(np.stack([ref[times[j]]for j in anchors]))
    clocks=np.array(times)
    association=clocks[targets]-clocks[anchors]
    baseline=t[1::2].astype("f")
    index=np.asarray(targets)//2
    query={"first":first@y,"rigid":global_rigid@y,"local":local@y}
    reference=[]
    manifest=json.loads((ROOT/"receipts/joint_motion.json").read_text())
    assert not manifest["failed"] and len(manifest["done"])==30
    from experiments.v8_joint_maps import PARTS
    task,=[f"build_{i}"for i,values in enumerate(PARTS)if s in values]
    dep=ROOT/f"receipts/joint_motion_{task}.json"
    assert sha(dep)==manifest["done"][task]
    outputs=json.loads(dep.read_text())["outputs"]
    for mode in MODES:
        f=DEST/s/mode/"trajectory.npz"
        assert outputs[f.relative_to(ROOT).as_posix()]==sha(f)
        with np.load(f,allow_pickle=False)as record:
            assert tuple(record.files)==NAMES
            if mode=="natural":
                assert np.array_equal(record["separate"],baseline)
            for name in NAMES:
                v=record[name]
                assert v.shape==baseline.shape and np.isfinite(v).all()
                estimated=v[index].astype("d")
                assert np.allclose(np.linalg.det(estimated[:,:3,:3]),1.,atol=2.e-5,rtol=0.)
                row=dict(scene=s,condition=mode,arm=name,live=len(v),pairs=len(targets),anchors=len(previous),
                         mean_gap_s=association.mean(),max_gap_s=association.max(),rank=float(rank[1]/max(rank[0],1.e-9)))
                for key,view in query.items():
                    dt,dw=difference(view,estimated)
                    row.update({key+"_mm":float(rms(dt)*1000.),key+"_deg":float(rms(dw)),
                                key+"_median_mm":float(np.median(dt)*1000.),key+"_median_deg":float(np.median(dw))})
                reference.append(row)
    return reference


def queue():
    jobs={s:(set(),"v8_joint_truth",[s],[f"results/joint_truth_{s}.csv"])for s in SET}
    run("joint_truth",jobs,4)
    save("joint_truth",[r for s in SET for r in read(ROOT/f"results/joint_truth_{s}.csv")])


if __name__=="__main__":
    os.umask(0o077)
    if not sys.argv[1:]:
        queue()
    else:
        key,=sys.argv[1:]
        save("joint_truth_"+key,evaluate(key))
