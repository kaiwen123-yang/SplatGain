"""Seven-sequence matched-packet trajectory report. No cross-space claim.

A common set is formed separately for each sequence, then each sequence
receives one vote. C6 modifies the C5 map, not the issued trajectory. R0
is a separate exploratory recovery branch and is not substituted for C0.
"""
import argparse
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT/"src")]
from experiments.s9_report import read, save
from experiments.v3_track_common import records
from splatgain.v3.tum import associate, pairs, reference_rows, role

SCENES = ("desk", "xyz", "1_desk2", "1_room", "3_long_office_household", "2_xyz", "2_desk")
ARMS = ("C0", "C1", "C2", "C3", "C3W", "C4", "C5", "C7")
METRICS = ("ate_rmse_m", "first_m", "first_deg", "rpe_translation_rmse_m", "rpe_rotation_rmse_rad")


def query_support(scene, packets, reference):
    """Use the original full pairing. Missing queries keep their place and label."""
    matches = associate([t for t, _, _ in packets], reference)
    for index, (t, d, _) in enumerate(packets):
        if role(index, 40) == "query":
            yield dict(scene=scene, index=index, rgb_time=t, depth_time=d,
                       status="ok" if t in matches else "missing_reference",
                       reference_time=matches.get(t, ""))


def aggregate(rows):
    table = {(r["scene"], r["arm"]): r for r in rows}
    if len(table) != len(rows) or set(table) != {(s, a) for s in SCENES for a in ARMS}:
        raise ValueError("incomplete or duplicate scene/arm pair")
    for scene in SCENES:
        check = {(r["attempted"], r["matched"], r["first_index"]) for r in rows if r["scene"] == scene}
        if len(check) != 1:
            raise ValueError("different trajectory support")
    for arm in ARMS:
        sample = [table[s, arm] for s in SCENES]
        row = dict(arm=arm, scenes=len(SCENES), attempted=sum(r["attempted"] for r in sample),
                   accepted=sum(r["accepted"] for r in sample), matched=sum(r["matched"] for r in sample))
        for metric in METRICS:
            y = np.array([r[metric] for r in sample])
            x = np.array([table[s, "C0"][metric] for s in SCENES])
            if not np.isfinite(y).all():
                raise ValueError("undefined trajectory error")
            diff = y-x
            row[metric] = y.mean()
            row[metric+"_lower"] = int((diff < -1.e-10).sum())
            row[metric+"_higher"] = int((diff > 1.e-10).sum())
        yield row


def link_summary(scene, links):
    """Offline, one-step comparisons conditioned on the actual trigger."""
    direct = [r for r in links if r["status"] == "keyframe"]
    def conflict(r):
        return float(r["conflict_mm"]) > 20 or float(r["conflict_deg"]) > 1
    cohorts = (("C1", "kept", [r for r in direct if not conflict(r)]),
               ("C1", "conflict", [r for r in direct if conflict(r)]),
               ("C3", "accepted", [r for r in links if r["decision"] == "accept"]))
    for arm, action, group in cohorts:
        valid = [r for r in group if r.get("C0_mm") and r.get(arm+"_mm")]
        row = dict(scene=scene, arm=arm, action=action, triggers=len(group), matched=len(valid))
        if valid:
            for unit in ("mm", "deg"):
                x = np.asarray([float(r["C0_"+unit]) for r in valid])
                y = np.asarray([float(r[arm+"_"+unit]) for r in valid])
                row.update({unit+"_lower": int(np.count_nonzero(y < x-1.e-8)),
                            unit+"_higher": int(np.count_nonzero(y > x+1.e-8)),
                            unit+"_C0_mean": float(np.mean(x)), unit+"_mean": float(np.mean(y))})
        yield row


def audit_links(folder):
    locations = dict(desk="fr1", xyz="fr1", **{"1_desk2": "desk2", "1_room": "room",
                     "3_long_office_household": "office", "2_xyz": "fr2_xyz", "2_desk": "fr2_desk"})
    for scene in SCENES:
        data = read(folder/locations[scene]/"links.csv")
        observed = [r for r in data if r["scene"] == scene]
        if not observed:
            raise ValueError("missing keyframe decisions")
        yield from link_summary(scene, observed)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, required=True)
    p.add_argument("--base", type=Path, required=True)
    p.add_argument("--source", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--receipts", type=Path, default=ROOT/"results/v3/track")
    args = p.parse_args()
    rows, slots = [], []
    for scene in SCENES:
        key = "1_"+scene if scene in ("desk", "xyz") else scene
        root = args.root/("rgbd_dataset_freiburg"+key)
        slots.extend(query_support(scene, pairs(root)[0], reference_rows(root)[0]))
        controls, _, _ = records(args.root, args.base, args.source, scene)
        rows.extend(dict(scene=scene, **r) for r in controls if r["support"] == "common")
    totals = list(aggregate(rows))
    decisions = list(audit_links(args.receipts))
    args.output.mkdir(parents=True, exist_ok=False)
    save(args.output/"queries.csv", slots)
    save(args.output/"paired.csv", rows)
    save(args.output/"macro.csv", totals)
    save(args.output/"decisions.csv", decisions)
