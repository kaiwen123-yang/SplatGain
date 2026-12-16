"""Local RGB-D, trajectory, keyframe and active submap films. Never publish media.

The tracking and map runs are sealed before this offline renderer reads any
query or motion-capture image. Only accepted C5 writes enter C6 replay.
"""
import argparse
from functools import lru_cache
import json
from pathlib import Path
import subprocess
import sys

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT/"src")]
from experiments.s8_joint import low, setup
from experiments.s9_report import read
from experiments.v3_tum_map import verify_track
from splatgain.seedmap import SeedMap
from splatgain.stream import read_frames
from splatgain.v3.tum import pairs, poses, role
from splatgain.v3_track_anchor import Anchored

W, H = 1280, 900
BG, PANEL, LINE = (12, 20, 34), (19, 33, 51), (42, 60, 82)
WHITE, MUTE = (239, 244, 251), (164, 185, 207)
CYAN, GOLD, PINK, GREEN = (67, 220, 234), (255, 184, 76), (248, 103, 136), (114, 222, 169)
COLORS = np.asarray([CYAN, GOLD, (144, 120, 240), GREEN, PINK, (103, 155, 250)], dtype=np.uint8)
FONT = None


@lru_cache
def font(size, face):
    return ImageFont.truetype(str(FONT) if face == "cn" else face, size)


def label(draw, p, message, size=18, color=WHITE, align="lm", face="cn"):
    draw.text(p, message, font=font(size, face), fill=color, anchor=align)


def latin(draw, p, message, size=18, color=WHITE, align="lm", bold=False):
    label(draw, p, message, size, color, align, "DejaVuSans-Bold.ttf" if bold else "DejaVuSans.ttf")


def color_depth(z):
    levels = np.rint(np.clip((z-.3)/3.7, 0., 1.)*255.).astype(np.uint8)
    colored = cv2.applyColorMap(255-levels, cv2.COLORMAP_TURBO)[..., ::-1].copy()
    colored[z <= 0] = (2, 5, 10)
    return colored


def world_xy(points, origin):
    return np.asarray(points) @ origin[:2, :3].T


class Chart:
    def __init__(self, extents, origin, pad):
        self.origin = origin
        self.mid = (extents[0]+extents[1])/2.
        self.scale = float(np.min(np.array([538., 204.])/(extents[1]-extents[0]+pad*2.)))
        self.base = np.full((240, 576, 3), PANEL, dtype=np.uint8)
        tick = min((.1, .2, .5, 1., 2., 5.), key=lambda step: abs(self.scale*step-76.))
        self.tick = tick
        gap = tick*self.scale
        for x in np.arange(288 % gap, 576, gap):
            cv2.line(self.base, (int(x), 0), (int(x), 239), (31, 48, 68), 1)
        for y in np.arange(120 % gap, 240, gap):
            cv2.line(self.base, (0, int(y)), (575, int(y)), (31, 48, 68), 1)

    def project(self, p):
        xy = world_xy(p, self.origin)
        return np.rint((xy-self.mid)*[self.scale, -self.scale]+[288., 120.]).astype(np.int32)

    def track(self, visits, pose, i, color, thick, keys):
        p = tuple(self.project(pose[:3, 3]))
        if visits and (i-visits[-1][0] == 1 or
                       (i-visits[-1][0] == 2 and role(i-1, 40) == "query")):
            cv2.line(self.base, visits[-1][1], p, color, thick, cv2.LINE_AA)
        if keys and i % 8 == 0:
            cv2.circle(self.base, p, 3, color, -1, cv2.LINE_AA)
        visits.append((i, p))

    def scatter(self, anchored):
        field = anchored.model.field
        points = self.project(field.center.numpy())
        x, y = points.T
        keep = (x >= 0) & (y >= 0) & (x < 576) & (y < 240)
        chart = self.base.copy()
        colors = COLORS[(anchored.owner[keep]//64) % len(COLORS)]
        chart[y[keep], x[keep]] = colors
        current = anchored.last_frame.pose
        p, q = self.project([current[:3, 3], current[:3, 3]+.55*current[:3, 2]])
        cv2.circle(chart, tuple(p), 6, BG, -1, cv2.LINE_AA)
        cv2.circle(chart, tuple(p), 4, WHITE, -1, cv2.LINE_AA)
        cv2.arrowedLine(chart, tuple(p), tuple(q), WHITE, 2, cv2.LINE_AA, tipLength=.3)
        return chart


def key_event(key, i, comparisons, closures, predicted, held):
    if held:
        return "留出查询  ·  仅展示，不参与估姿与建图", MUTE
    if key == "desk":
        for hit in (32, 160, 320):
            if hit <= i <= hit+12 and hit in comparisons:
                row = comparisons[hit]
                return (f"#{hit}  直连冲突   {float(row['conflict_mm']):.1f} mm   "
                        f"{float(row['conflict_deg']):.2f}°   C3 拒绝修正"), PINK
    if i not in predicted["C0"]:
        ok = i in predicted[list(predicted)[-1]]
        return ("C0 失跟  ·  对照仍有位姿" if ok else "C0 与对照均失跟"), PINK
    if key == "1_desk2" and 311 <= i <= 325:
        return "第 311 对  ·  C0 重新捕获，失跟记录保留", GREEN
    past = [j for j in closures if j <= i and i-j <= 11]
    if past:
        latest = max(past)
        return f"第 {latest} 对  ·  旧关键帧 {closures[latest]} 参与重定位", GOLD
    return ("建图关键帧" if i % 8 == 0 else "传感器跟踪"), GREEN


def prepare(root, base, folder, comparisons):
    key = folder.name
    packets, _ = pairs(root)
    truth = poses(root, [t for t, _, _ in packets])
    runs = {}
    if key == "desk":
        runs["C1"] = verify_track(packets, read(base/(key+"_kf")/"track.csv"))
    runs["C0"] = verify_track(packets, read(base/(key+"_40")/"track.csv"))
    runs["R0" if key == "1_desk2" else "C7"] = verify_track(
        packets, read(folder.parent/"recovery"/key/"R0"/"track.csv" if key == "1_desk2"
                      else folder/"C7"/"track.csv"))
    first = next(i for i, (t, _, _) in enumerate(packets) if t in truth and i in runs["C0"])
    origin = truth[packets[first][0]] @ np.linalg.inv(runs["C0"][first])
    reference = {i: np.linalg.solve(origin, truth[t]) for i, (t, _, _) in enumerate(packets) if t in truth}
    writes = verify_track(packets, read(folder/"C5"/"track.csv"))
    path = folder/"C5"/"revisions.csv"
    revisions = {int(r["index"]): r for r in read(path)} if path.exists() else {}
    closures = {int(r["index"]): r["anchor"] for r in read(folder/"C7"/"events.csv")
                if r["status"] == "accepted" and key != "1_desk2"}
    links = {}
    if key == "desk":
        links = {int(r["index"]): r for r in read(comparisons) if r["scene"] == key}
    extent = np.array([T[:3, 3] for group in [reference, *runs.values()] for T in group.values()])
    xy = world_xy(extent, origin)
    extents = (xy.min(0), xy.max(0))
    return packets, reference, origin, runs, writes, revisions, closures, links, extents


def render(root, base, folder, comparisons):
    key = folder.name
    setup_data = prepare(root, base, folder, comparisons)
    packets, truth, origin, runs, writes, revisions, closures, links, extents = setup_data
    name = root.name.removeprefix("rgbd_dataset_freiburg")
    family, scene = name.split("_", 1)
    title = f"TUM  /  fr{family}/{scene}"
    colors = {"C1": PINK, "C0": CYAN, "C7": GOLD, "R0": GOLD, "ref": WHITE}
    names = {"C1": "C1 直连", "C0": "C0 相邻", "C7": "C7 重定位", "R0": "R0 恢复", "ref": "参考"}
    track, chart = Chart(extents, origin, .1), Chart(extents, origin, 1.85)
    history = {arm: [] for arm in ["ref", *runs]}
    first_reference = min(truth)
    map_image = chart.base.copy()
    model = Anchored()
    template = Image.new("RGB", (W, H), BG)
    draw = ImageDraw.Draw(template)
    latin(draw, (32, 32), "SplatGain", 26, CYAN, bold=True)
    latin(draw, (205, 32), title, 22, WHITE)
    draw.line((32, 62, 1248, 62), LINE, 1)
    latin(draw, (32, 84), "01", 15, CYAN, bold=True)
    label(draw, (65, 83), "原始 RGB", 19)
    latin(draw, (672, 84), "02", 15, CYAN, bold=True)
    label(draw, (705, 83), "配准深度", 19)
    label(draw, (850, 84), "黑色为缺测", 15, MUTE)
    latin(draw, (968, 84), "0.3 m", 14, MUTE)
    template.paste(Image.fromarray(color_depth(np.linspace(.3, 4., 174)[None].repeat(9, 0))), (1018, 80))
    latin(draw, (1248, 84), "4 m", 14, MUTE, "rm")
    latin(draw, (32, 568), "03", 15, CYAN, bold=True)
    label(draw, (65, 567), "轨迹与关键帧", 18)
    start = 218
    for arm in history:
        draw.line((start, 568, start+15, 568), fill=colors[arm], width=3)
        label(draw, (start+21, 567), names[arm], 15, colors[arm])
        start += 94 if arm != "ref" else 70
    latin(draw, (672, 568), "04", 15, CYAN, bold=True)
    label(draw, (705, 567), "C6 高斯中心与子图", 18)
    basis = "首帧系俯视" if 0 in truth else f"参考从 #{min(truth)} 对齐 C0"
    label(draw, (32, 849), f"{basis}  ·  格距 {track.tick:g} m  ·  圆点表示已接受的关键帧", 15, MUTE)
    label(draw, (672, 849), f"格距 {chart.tick:g} m  ·  每 64 对一组，六色循环  ·  白箭头为写图相机", 15, MUTE)
    draw.rectangle((32, 876, 1248, 879), LINE)
    for i, (t, d, line) in enumerate(packets):
        f = next(read_frames([line], root))
        if i % 8 == 0 and i in writes:
            if i in revisions:
                revision = revisions[i]
                model.revise(int(revision["anchor"]), np.asarray(json.loads(revision["after"])), "replay")
            model.integrate(i, low(f, writes[i]))
            map_image = chart.scatter(model)
        held = role(i, 40) == "query"
        if i in truth:
            track.track(history["ref"], truth[i], i, WHITE, 1, False)
        for arm, poses_by_index in runs.items():
            if i in poses_by_index:
                track.track(history[arm], poses_by_index[i], i, colors[arm], 1, True)
        trail = track.base.copy()
        for arm, visits in history.items():
            if visits and visits[-1][0] == i:
                cv2.circle(trail, visits[-1][1], 6, colors[arm], 2, cv2.LINE_AA)
        canvas = template.copy()
        canvas.paste(Image.fromarray(cv2.resize(np.rint(f.rgb*255).astype(np.uint8),
                                               (576, 432), interpolation=cv2.INTER_AREA)), (32, 105))
        canvas.paste(Image.fromarray(cv2.resize(color_depth(f.depth), (576, 432),
                                               interpolation=cv2.INTER_NEAREST)), (672, 105))
        canvas.paste(Image.fromarray(trail), (32, 590))
        canvas.paste(Image.fromarray(map_image), (672, 590))
        draw = ImageDraw.Draw(canvas)
        if i > first_reference and i not in truth:
            draw.rounded_rectangle((44, 600, 196, 631), 5, fill=BG)
            label(draw, (55, 615), "无匹配动捕参考", 16, GOLD)
        latin(draw, (1248, 33), f"#{i:04d} / {len(packets)-1:04d}    +{t-packets[0][0]:06.2f} s", 18, MUTE, "rm")
        latin(draw, (608, 84), f"RGB - D  {(t-d)*1000:+.1f} ms", 15, MUTE, "rm")
        message, color = key_event(key, i, links, closures, runs, held)
        label(draw, (973, 32), message, 17, color, "rm")
        label(draw, (1248, 567), f"写图 {model.model.frames} 次    {len(model.ids):,} 点", 17, MUTE, "rm")
        draw.rectangle((32, 876, 32+int(1216*(i+1)/len(packets)), 879), color)
        yield canvas
    sealed = folder/"C6"/"map.npz"
    if sealed.exists() and SeedMap.load(sealed).fingerprint != model.model.fingerprint:
        raise RuntimeError("C6 map mismatch")
    print(key, len(packets), model.model.frames, len(model.ids), "sealed" if sealed.exists() else "replayed")


def encode(args):
    global FONT
    FONT = args.font
    setup()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    frames = render(args.root, args.base, args.source, args.comparisons)
    if args.preview is not None:
        for i, frame in enumerate(frames):
            if i == args.preview:
                frame.save(args.output)
                return
        raise ValueError("invalid preview")
    tmp = args.output.with_suffix(".partial.mp4")
    if tmp.exists() or args.output.exists():
        raise FileExistsError("use a fresh destination")
    cmd = ["ffmpeg", "-nostdin", "-hide_banner", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24",
           "-s", f"{W}x{H}", "-r", "30", "-i", "pipe:0", "-an", "-filter_threads", "1", "-threads", "1",
           "-c:v", "libx264", "-preset", "veryfast", "-crf", "24", "-pix_fmt", "yuv420p",
           "-movflags", "+faststart", str(tmp)]
    with subprocess.Popen(cmd, stdin=subprocess.PIPE) as proc:
        try:
            for frame in frames:
                proc.stdin.write(frame.tobytes())
        finally:
            proc.stdin.close()
    if proc.returncode:
        raise RuntimeError("ffmpeg failure")
    tmp.rename(args.output)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("--base", type=Path, required=True)
    p.add_argument("--source", type=Path, required=True)
    p.add_argument("--font", type=Path, required=True, help="CJK font, e.g. wqy-zenhei.ttc")
    p.add_argument("--comparisons", type=Path, default=ROOT/"results/v3/track/fr1/links.csv")
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--preview", type=int)
    encode(p.parse_args())
