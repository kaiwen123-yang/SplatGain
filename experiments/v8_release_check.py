"""Check the published inference bundle; optionally verify D57's raw-input reruns."""
import argparse
import json
from pathlib import Path
import hashlib
import numpy as np

from experiments.v8_check import HERE, table

NAMES = ("replay_a", "replay_b")


def audit(file):
    row, = table(HERE/"inference.csv")
    assert row["model"]=="joint" and row["seed"]=="11"
    assert file.stat().st_size==int(row["size"])
    with file.open("rb") as f:
        assert hashlib.file_digest(f,"sha256").hexdigest()==row["sha256"]
    with np.load(file, allow_pickle=False) as storage:
        assert len(set(storage.files)) == len(storage.files) == int(row["arrays"]) == 100
        parameters = 0
        for k in storage.files:
            assert k.startswith(("solver.","action."))
            array = storage[k]
            assert array.dtype == np.float32 and np.isfinite(array).all()
            parameters += array.size
        assert parameters == int(row["parameters"]) == 42611050
    print("verified", file.name, parameters, row["sha256"])
    return row


def live(folder):
    from experiments.v4_queue import sha
    from experiments.v4_controls import save
    from splatgain.v8_read import load
    model, = table(HERE/"inference.csv")
    rows=[]
    for name in NAMES:
        d=folder/name
        record=json.loads((d/"session.json").read_text())
        row,=record["records"]
        assert record["kind"]=="joint" and record["model"]==model["sha256"]
        assert row["scheduled"]==row["writes"]==row["frames"]==row["detail"]==72
        assert row["field"]==sha(d/"0000/field.bin")
        assert row["camera"]==sha(d/"0000/tracker/mav0/gt_trajectory.csv")
        assert row["initial"]==sha(d/"0000/seed.sg16")
        a,b=load(d/"0000/field.bin")
        assert (len(a),len(b))==(64453,106347)
        depth=np.load(d/"read/depth_m.npy",allow_pickle=False)
        assert depth.shape==(480,640) and np.isfinite(depth).all() and depth.min()>=0.
        rows.append(dict(arm=name,tracker=record["tracker"],mapper=record["seed"],model=record["model"],
                         **{k:row[k]for k in ("writes","sensor","camera","initial","field","size",
                                             "total_old","total_new","width","groups")}))
    assert all(rows[0][k]==rows[1][k] for k in ("camera","sensor","tracker","mapper","model"))
    save("replay_files",rows)


if __name__=="__main__":
    if not __debug__:
        raise RuntimeError("enable assertions")
    cli=argparse.ArgumentParser()
    cli.add_argument("model",type=Path)
    cli.add_argument("--replays",type=Path)
    args=cli.parse_args()
    audit(args.model)
    if args.replays:
        live(args.replays)
