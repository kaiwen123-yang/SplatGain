"""Join six short consecutive event windows from full offline tracking videos."""
import argparse
from pathlib import Path
import subprocess


WINDOWS = [
    ("fr1_desk", [(12, 52), (140, 180), (300, 340)]),
    ("fr1_desk2", [(133, 173), (291, 331)]),
    ("fr1_room", [(1084, 1124)]),
]


def main(root, output):
    if output.exists():
        raise FileExistsError("choose a new clip name")
    cmd = ["ffmpeg", "-v", "error", "-nostdin", "-filter_complex_threads", "1"]
    filters = []
    for i, (key, ranges) in enumerate(WINDOWS):
        cmd.extend(["-threads", "1", "-i", str(root/(key+".mp4"))])
        select = "+".join(f"between(n,{a},{b})" for a, b in ranges)
        filters.append(f"[{i}:v]select='{select}',setpts=N/(8*TB)[s{i}]")
    parts = "".join(f"[s{i}]" for i in range(len(WINDOWS)))
    filters.append(f"{parts}concat=n={len(WINDOWS)}:v=1:a=0[film]")
    cmd.extend(["-filter_complex", ";".join(filters), "-map", "[film]", "-an", "-r", "8",
                "-c:v", "libx264", "-threads", "1", "-crf", "22", "-preset", "veryfast",
                "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(output)])
    subprocess.run(cmd, check=True)
    result = subprocess.check_output(["ffprobe", "-v", "error", "-select_streams", "v:0",
                                      "-show_entries", "stream=nb_frames", "-of", "csv=p=0", str(output)])
    if int(result) != sum(b-a+1 for _, ranges in WINDOWS for a, b in ranges):
        raise ValueError("unexpected slow-motion frame count")
    print(int(result), "frames")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("source", type=Path)
    p.add_argument("--output", type=Path, required=True)
    a = p.parse_args()
    main(a.source, a.output)
