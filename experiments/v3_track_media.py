"""Decode and audit the private tracking videos. Export numbers only."""
import argparse
import json
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT/"src")]
from experiments.s9_report import read, save
from experiments.v3_track_clips import WINDOWS
from splatgain.v3.tum import pairs


def inspect_video(path, frames, rate):
    info = json.loads(subprocess.check_output([
        "ffprobe", "-v", "error", "-select_streams", "v:0", "-count_frames",
        "-show_entries", "stream=width,height,codec_name,r_frame_rate,nb_read_frames,duration",
        "-of", "json", str(path)]))["streams"][0]
    if int(info["nb_read_frames"]) != frames or info["r_frame_rate"] != str(rate)+"/1":
        raise ValueError("packet or playback rate mismatch")
    return dict(codec=info["codec_name"], width=info["width"], height=info["height"],
                hz=rate, frames=frames, duration_s=info["duration"], bytes=path.stat().st_size)


def audit(root, source, films, seq):
    path = films/("fr"+seq+".mp4")
    if seq == "1_events":
        frames = sum(b-a+1 for _, ranges in WINDOWS for a, b in ranges)
        return dict(clip=seq, **inspect_video(path, frames, 8), holdout="", writes="", anchor_revisions="")
    packets, _ = pairs(root/("rgbd_dataset_freiburg"+seq))
    key = seq[2:] if seq in ("1_desk", "1_xyz") else seq
    rows = read(source/key/"C5"/"track.csv")
    written = sum(int(r["index"]) % 8 == 0 and bool(r["T_wc"]) for r in rows)
    revision = source/key/"C5"/"revisions.csv"
    return dict(clip=seq, **inspect_video(path, len(packets), 30), holdout=len(packets)//40,
                writes=written, anchor_revisions=len(read(revision)) if revision.exists() else 0)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("scenes", nargs="+")
    p.add_argument("--root", type=Path, required=True)
    p.add_argument("--source", type=Path, required=True)
    p.add_argument("--films", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    a = p.parse_args()
    save(a.output, [audit(a.root, a.source, a.films, scene) for scene in a.scenes])
