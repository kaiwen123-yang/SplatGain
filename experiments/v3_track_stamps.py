"""Sensitivity to repeated TUM motion-capture stamps. Never change RGB-D pairing.

Compare all unambiguous references with a hypothetical first or last reading
for each repeated timestamp. The first and last choices have identical time
keys but can differ geometrically. Mapping and queries use the full-stream
association before taking their fixed subsets.
"""
import argparse
from pathlib import Path
import sys

import numpy as np
from scipy.spatial.transform import Rotation

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT/"src")]
from experiments.s9_report import save
from splatgain.v3.tum import associate, pairs, reference_rows, role


def spread(a, b):
    x, y = np.asarray(a, float), np.asarray(b, float)
    translation = np.linalg.norm(x[:3]-y[:3])*1000
    rotation = Rotation.from_quat(x[3:]).inv()*Rotation.from_quat(y[3:])
    return translation, np.degrees(rotation.magnitude())


def audit(scene, packets, clean, repeated):
    if set(clean) & set(repeated):
        raise ValueError("ambiguous stamp retained")
    first = clean.copy()
    last = clean.copy()
    rows, checks, changed = [], [], []
    conflicts = {}
    for t, group in sorted(repeated.items()):
        first[t], last[t] = group[0][1], group[-1][1]
        mm, deg = spread(first[t], last[t])
        conflicts[t] = (mm, deg)
        rows.append(dict(scene=scene, stamp=t, lines="|".join(str(i) for i, _ in group),
                         count=len(group), first_last_mm=mm, first_last_deg=deg))
    for holdout in (0, 40):
        selected = {t: i for i, (t, _, _) in enumerate(packets) if role(i, holdout) == "sensor"}
        before = associate(selected, first)
        if set(first) != set(last):
            raise ValueError("first/last treatment changes timestamp identities")
        after = associate(selected, clean)
        groups = {"sensor40" if holdout else "all": list(selected)}
        if not holdout:
            groups["query_in_all"] = [t for t, i in selected.items() if role(i, 40) == "query"]
            groups["map_in_all"] = [t for t, i in selected.items() if i % 8 == 0]
        for label, times in groups.items():
            shifted = [t for t in times if t in before and t in after and before[t] != after[t]]
            lost = [t for t in times if t in before and t not in after]
            added = [t for t in times if t not in before and t in after]
            picks = [t for t in times if before.get(t) in repeated]
            distances = [spread(first[before[t]], clean[after[t]]) for t in shifted]
            checks.append(dict(scene=scene, subset=label, paired=len(times),
                               distinct_clean=len(clean), conflict_groups=len(repeated),
                               excluded_rows=sum(len(g) for g in repeated.values()),
                               matches_before=sum(t in before for t in times),
                               matches_after=sum(t in after for t in times),
                               selected_duplicates=len(picks), reassigned=len(shifted),
                               lost=len(lost), added=len(added), changed=len(shifted)+len(lost)+len(added),
                               max_first_last_mm=max((conflicts[before[t]][0] for t in picks), default=0.),
                               max_first_last_deg=max((conflicts[before[t]][1] for t in picks), default=0.),
                               max_reassign_mm=max((m for m, _ in distances), default=0.),
                               max_reassign_deg=max((d for _, d in distances), default=0.)))
            for t in sorted(shifted+lost+added):
                changed.append(dict(scene=scene, subset=label, index=selected[t],
                                    old=before.get(t, ""), new=after.get(t, "")))
    return rows, checks, changed


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("scenes", nargs="+")
    p.add_argument("--root", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    args = p.parse_args()
    groups = [[], [], []]
    for scene in args.scenes:
        path = args.root/("rgbd_dataset_freiburg"+scene)
        for target, values in zip(groups, audit(scene, pairs(path)[0], *reference_rows(path)), strict=True):
            target.extend(values)
    args.output.mkdir(parents=True, exist_ok=False)
    for table, name in zip(groups, ("repeats", "sensitivity", "changes"), strict=True):
        if table:
            save(args.output/(name+".csv"), table)
