"""Verify shutdown counts and pose timestamps independently of saved image counts."""
import argparse
import csv
import json
import re
from pathlib import Path

from s0_external import CLIPS, file_hash


def audit(folder, outputs):
    result = {}
    for scene in CLIPS:
        base = folder/scene
        r = json.loads((base/"receipt.json").read_text())
        if any(d["clips"][scene]["receipt"]!=r for d in outputs):
            raise ValueError("receipt mismatch")
        with (base/"mav0/gt_trajectory.csv").open() as f:
            stamps = [int(x[0]) for x in list(csv.reader(f))[1:]]
        checks = result[scene] = {}
        for arm,record in r["trials"].items():
            d = base/arm
            log = (d/"run.log").read_text(errors="replace")
            stale = re.findall(r"Dropping stale sensor queues at shutdown: depth=(\d+)",log)
            dropped = sum(map(int,stale))
            with (d/"gt_trajectory.csv-gs.csv").open() as f:
                actual = [int(x[0]) for x in list(csv.reader(f))[1:]]
            if stamps!=actual:
                raise ValueError("pose timestamp coverage changed")
            integrated = int(record["external"]["save_iteration_frames"])
            if integrated+dropped!=len(stamps):
                raise ValueError("unexplained integration gap")
            checks[arm] = dict(inputs=len(stamps),integrated=integrated,log_hash=file_hash(d/"run.log"),
                               shutdown_depth=dropped,initialization_failures=log.count("Not enough matches, cannot initialise"))
    return result


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs",required=True,type=Path)
    parser.add_argument("--folder",required=True,type=Path)
    args = parser.parse_args()
    results = [json.loads((args.folder/f"{k}.json").read_text()) for k in ("geometry","rgb")]
    report = audit(args.runs,results)
    with (args.folder/"audit.json").open("x",encoding="utf8",newline="") as output:
        json.dump(report,output,indent=2)
        output.write("\n")
