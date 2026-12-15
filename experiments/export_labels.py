"""Join point-level probes with pre-write features. No outcome columns in X."""
import argparse
import csv
from pathlib import Path
import sys
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from splatgain.real.mapping import load_event, action_digest
from splatgain.real.verify import load, check


def export(sequence, archive, probes, directory):
    from splatgain.real.sequence import Sequence
    m = load(archive / "manifest.json")
    seq = Sequence(sequence, m["config"]["stride"])
    check(m["sequence_sha256"] == seq.sha, "Bad manifest")
    runs = load(probes) if probes.is_file() else [
        load(probes / f"{i:05d}.json") for i in range(len(m["events"]))]
    features, labels = [], []
    for frame, row, probe in zip(seq.mapping(), m["events"], runs, strict=True):
        i = row["index"]
        old, action = load_event(archive, i)
        check(old.fingerprint == row["before"] and frame.fingerprint == row["input_hash"]
              and action_digest(action) == row["action"], "Modified training input")
        check(probe["name"] == m["name"] and probe["after"] == row["after"]
              and probe["event"] == i and probe["tol"] == .10, "Incorrect intervention")
        check(len(probe["points"]) == len(action["extra"]), "Missing probes")
        for j, point in enumerate(probe["points"]):
            pixel = point["pixel"]
            check(j == point["local_id"] and int(action["peak_pixels"][j]) == pixel
                  and float(action["peak_scores"][j]) == point["rgb_mse"], "Wrong peak")
            y, x = divmod(pixel, frame.size[1])
            identity = dict(scene=seq.name, event=i, frame=frame.uid, local_id=j)
            patch = frame.depth[max(0, y-1):y+2, max(0, x-1):x+2]
            supported = patch[patch > 0]
            features.append(dict(**identity, u=x, v=y, z_m=float(frame.depth[y, x]),
                                 depth_span_m=float(np.ptp(supported)),
                                 valid_neighbor_fraction=float(supported.size/patch.size),
                                 sigma_m=float(action["extra"][j, 3]),
                                 rgb_mse=point["rgb_mse"]))
            counts = np.asarray(point["transitions"], dtype=np.int64)
            check(counts.shape == (4, 4) and counts.min() >= 0, "Bad transition table")
            g, h = int(counts[:, 1].sum()-counts[1, 1]), int(counts[1].sum()-counts[1, 1])
            check((g, h, g-h) == (point["gain"], point["harm"], point["net"]), "Bad target")
            labels.append(dict(**identity, references=int(counts.sum()), recovered=g, damaged=h,
                               net=g-h, to_near=int(counts[1, 0]), to_far=int(counts[1, 2]),
                               to_miss=int(counts[1, 3])))
    check(len(labels) > 0, "No optional actions")
    directory.mkdir(parents=True, exist_ok=False)
    for name, rows in [("features", features), ("targets", labels)]:
        with (directory / f"{name}.csv").open("x", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
            w.writeheader()
            w.writerows(rows)
    return len(labels)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for arg in ("sequence", "archive", "probes", "out"):
        p.add_argument(arg, type=Path)
    args = p.parse_args()
    print(export(args.sequence, args.archive, args.probes, args.out), "paired candidates")
