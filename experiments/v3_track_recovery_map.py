"""Score recovery trajectories on all or only previously integrated keyframes.

The locked arm changes only which camera poses map keyframes use. It retains
the full recovered sensor chain including all intermediate non-map frames.
"""
import argparse
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT/"src")]
from experiments.s8_joint import setup
from experiments.s9_report import read, save
from experiments.v3_track_score import check
from experiments.v3_tum_map import verify_track
from splatgain.v3.tum import pairs


def lock_slots(packets, old, recovered):
    base = verify_track(packets, old)
    verify_track(packets, recovered)
    return [dict(r, T_wc="", status="locked_out") if int(r["index"]) % 8 == 0
            and int(r["index"]) not in base else r for r in recovered]


def run(root, base, source, arms, device):
    packets, _ = pairs(root)
    original = read(base)
    for arm in arms:
        name = arm[:2].replace("R5", "C5").replace("R7", "C7")
        trace = source/name/"track.csv"
        if arm.endswith("L"):
            locked = lock_slots(packets, original, read(trace))
            trace = source/(arm+"_track.csv")
            save(trace, locked)
            name = arm
        check(root, trace, source/(name+"_map"), name, device)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("--source", type=Path, required=True)
    p.add_argument("--base", type=Path, required=True)
    p.add_argument("--arms", nargs="+", choices=("R0", "R5", "R7", "R0L", "R5L"), default=["R0", "R5", "R7"])
    p.add_argument("--device", default="cuda", choices=("cuda", "cpu"))
    args = p.parse_args()
    setup()
    run(args.root, args.base, args.source, args.arms, args.device)
