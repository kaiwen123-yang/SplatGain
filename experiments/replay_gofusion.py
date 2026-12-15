"""Replay archived GOFusion statistics without loading any RGB, depth or pose data.

No arguments: use public aggregate counts. --archive: reconstruct those counts
from an optional read-only experiment tree. Never re-train or render here.
"""
import argparse
import csv
import json
from pathlib import Path

import numpy as np


DEFAULT = Path(__file__).resolve().parents[1] / "results" / "gofusion_replay.json"
SCENES = ("desk", "office")
RUNS = ("base", "repeat", "off", "align", "past", "mlp", "attention")
MODES = ("se3", "anchor")
METRICS = ("psnr", "ssim", "lpips")
EVENTS = tuple(range(0, 200, 20))
HELD = tuple(range(4, 250, 5))


def require(ok, message):
    if not ok:
        raise ValueError(message)


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def read_csv(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def scores(rows, expected):
    """Pair by held-out frame and alignment, never by CSV row order."""
    by_key = {}
    for row in rows:
        key = (row["mode"], int(row["frame"]))
        require(key not in by_key, "duplicate score")
        by_key[key] = [float(row[k]) for k in METRICS]
    require(set(by_key) == {(m, i) for m in MODES for i in expected}, "wrong held-out split")
    data = np.array([[by_key[m, i] for i in expected] for m in MODES])
    require(np.isfinite(data).all(), "non-finite metric")
    return data


def peak_sets(xy, k):
    """Keys are per-event image positions, never 3D surface identities."""
    require(xy.ndim == 2 and xy.shape[1] == 2 and xy.dtype.kind in "iu", "invalid xy")
    require(0 < k <= len(xy), "invalid quota")
    require(((xy >= 0) & (xy < [640, 480])).all(), "peak outside image")
    x, y = xy.astype(np.int64).T
    tiles = (y // 8) * 80 + x // 8
    require(len(np.unique(tiles)) == len(xy), "duplicate 8x8 tile")
    return set((y * 640 + x)[:k]), set(tiles[:k])


def read_peaks(folder, event):
    i = event["idx"]
    with np.load(folder / f"e{i:04d}.npz", allow_pickle=False) as data:
        require(data["index"].item() == i, "mismatched event index")
        xy = data["xy"]  # lazy NPZ access, no image member read
    require(len(xy) == event["n"], "event size mismatch")
    return peak_sets(xy, event["selected"])


def compare_events(scene, events):
    rows = []
    for e in events:
        p, t = read_peaks(scene / "base", e)
        q, u = read_peaks(scene / "repeat", e)
        rows.append(dict(index=e["idx"], candidates=e["n"], selected=e["selected"],
                         same_pixel=len(p & q), same_tile=len(t & u)))
    return rows


def extract_scene(scene):
    split = read_csv(scene / "vo" / "split.csv")
    expected = [(i, "held" if i in HELD else "map") for i in range(250)]
    require([(int(row["frame"]), row["role"]) for row in split] == expected, "split mismatch")
    runs = {}
    for name in RUNS:
        folder = scene / name
        log = read_json(folder / "events.json")
        require(log["method"] == ("base" if name == "repeat" else name), "wrong run")
        events = log["events"]
        require(tuple(e["idx"] for e in events) == EVENTS, "event sequence mismatch")
        if name == "base":
            baseline = events
        for ref, e in zip(baseline, events):
            k = 0 if name == "off" else (ref["n"] + 1) // 2
            require((ref["n"], k) == (e["n"], e["selected"]), "event quota mismatch")
            require(0 <= e["replaced"] <= k, "invalid replacement count")
        data = scores(read_csv(folder / "heldout" / "lpips.csv"), HELD)
        if name == "base":
            reference = data
        row = dict(selected=sum(e["selected"] for e in events),
                   replaced_in_own_pool=sum(e["replaced"] for e in events),
                   mean_rank_ms=float(np.mean([e["rank_ms"] for e in events])))
        for idx, mode in enumerate(MODES):
            row[mode] = dict(zip(METRICS, data[idx].mean(axis=0).tolist()))
            row[mode]["lower_lpips_frames"] = int(np.sum(data[idx, :, 2] < reference[idx, :, 2]))
        runs[name] = row
    return {"runs": runs, "base_repeat_overlap": compare_events(scene, baseline)}


def extract(root):
    return {"schema": 1, "source": "TUM RGB-D archived short clips",
            "mapped_per_scene": 200, "held_per_scene": len(HELD),
            "scenes": {name: extract_scene(root / name) for name in SCENES}}


def report(payload, mode="se3"):
    require(payload["schema"] == 1 and payload["mapped_per_scene"] == 200
            and payload["held_per_scene"] == len(HELD), "wrong protocol")
    lines = [f"Archive replay | {mode} | 200 mapping + 50 held-out views per scene"]
    for scene in SCENES:
        part = payload["scenes"][scene]
        rows, runs = part["base_repeat_overlap"], part["runs"]
        require(tuple(r["index"] for r in rows) == EVENTS, "missing or reordered event")
        for r in rows:
            require(0 <= r["same_pixel"] <= r["same_tile"] <= r["selected"]
                    == (r["candidates"] + 1) // 2 <= 2400 and r["selected"] > 0, "bad overlap")
        k = sum(r["selected"] for r in rows)
        pix, tile = (sum(r[field] for r in rows) for field in ("same_pixel", "same_tile"))
        lines.append(f"{scene} | base-repeat selected peaks {k} | "
                     f"exact pixel {pix/k:.2%} | same tile {tile/k:.2%}")
        lines.append("run       selected   PSNR    SSIM    LPIPS   delta LPIPS   lower/50   rank ms/event")
        for name in RUNS:
            row = runs[name]
            n = row["selected"]
            require(n == (0 if name == "off" else k), "inconsistent quota")
            require(0 <= row["replaced_in_own_pool"] <= n and np.isfinite(row["mean_rank_ms"])
                    and row["mean_rank_ms"] >= 0, "invalid event diagnostics")
            m = row[mode]
            p, s, l = (m[f] for f in METRICS)
            require(np.isfinite([p, s, l]).all() and 0 <= m["lower_lpips_frames"] <= len(HELD),
                    "invalid held-out diagnostics")
            delta = l - runs["base"][mode]["lpips"]
            lines.append(f"{name:10s}{n:7d} {p:7.3f} {s:7.4f} {l:8.6f} {delta:+12.6f}"
                         f" {m['lower_lpips_frames']:8d} {row['mean_rank_ms']:13.2f}")
    return "\n".join(lines)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path, help="optional original clip archive root")
    parser.add_argument("--output", type=Path, help="export aggregate JSON with --archive")
    parser.add_argument("--mode", choices=MODES, default="se3")
    args = parser.parse_args()
    if args.output and not args.archive:
        parser.error("--output requires --archive")
    payload = extract(args.archive) if args.archive else read_json(DEFAULT)
    print(report(payload, args.mode))
    if args.output:
        args.output.write_text(json.dumps(payload, indent=2, allow_nan=False) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
