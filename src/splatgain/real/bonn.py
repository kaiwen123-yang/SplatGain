"""Prepare a small Bonn static_close_far clip and independent Leica query depths.

Supply a local TUM-format sequence and the official 1mm section ZIP or a
little-endian XYZ float32 cache of its points. Only --fetch enables network I/O.
"""
import argparse
import hashlib
import io
import json
from pathlib import Path
from urllib.request import Request, urlopen
from zipfile import ZipFile
from zlib import crc32

import numpy as np

from ..geometry import so3_exp, so3_log

K = np.array([[542.822841, 0, 315.593520], [0, 542.576870, 237.756098], [0, 0, 1]])
DIST = np.array([0.039903, -0.099343, -0.000730, -0.000144, 0.0])
HEIGHT, WIDTH = 480, 640
ROS = np.array([[-1, 0, 0], [0, 0, 1], [0, 1, 0]])
TM = np.array([[1.0157, 0.1828, -0.2389, 0.0113],
               [0.0009, -0.8431, -0.6413, -0.0098],
               [-0.3009, 0.6147, -0.8085, 0.0111], [0., 0., 0., 1.]])
# Published T_m has a similarity scale. Preserve it in Z, not the rotation.
_U, _S, _VT = np.linalg.svd(TM[:3, :3])
R_MC = _U @ _VT
SCALE = float(_S.mean())
COUNT = 54_676_774
BASE = "https://www.ipb.uni-bonn.de/html/projects/rgbd_dynamic2019/"
IMAGES_URL = BASE + "rgbd_bonn_static_close_far.zip"
SCAN_URL = BASE + "rgbd_bonn_groundtruth_1mm_section.zip"
IMAGE_BYTES = 1_034_619_467
SCAN_BYTES = 676_032_657
SCAN_SHA256 = "1ce515267759537eb534ba14327f81e98a3459c7d956bd4b23a9964f69467d35"
CLIP = range(8, 104, 3)


def _get_range(url, size, start, end):
    """Read [start,end) from the pinned official file, refuse whole-file fallbacks."""
    expected = f"bytes {start}-{end - 1}/{size}"
    request = Request(url, headers={"Range": f"bytes={start}-{end - 1}",
                                   "Accept-Encoding": "identity"})
    with urlopen(request, timeout=90) as response:
        if response.status != 206 or response.headers.get("Content-Range") != expected:
            raise OSError("Range unsupported or Bonn archive version changed")
        chunk = response.read(end - start + 1)
    if len(chunk) != end - start:
        raise OSError("incorrect byte count in response")
    return chunk


class _ZipRanges(io.RawIOBase):
    """Read-only seekable window over a remote ZIP. Keep at most 96 MiB."""
    def __init__(self, url, size, block=4 << 20):
        self.url, self.size, self.block = url, size, block
        self.position = 0
        self.cache = {}

    def seekable(self):
        return True

    def readable(self):
        return True

    def seek(self, offset, whence=0):
        target = (0, self.position, self.size)[whence] + offset
        if target < 0:
            raise OSError("negative ZIP offset")
        self.position = target
        return target

    def tell(self):
        return self.position

    def read(self, n=-1):
        stop = self.size if n < 0 else min(self.size, self.position + n)
        result = bytearray()
        while self.position < stop:
            start = (self.position // self.block) * self.block
            end = min(start + self.block, self.size)
            if start not in self.cache:
                if (len(self.cache) + 1) * self.block > 96 << 20:
                    raise OSError("clip would exceed the range budget")
                self.cache[start] = _get_range(self.url, self.size, start, end)
            result.extend(self.cache[start][self.position - start:min(end, stop) - start])
            self.position = min(end, stop)
        return bytes(result)


def _extract_clip(archive, root, audit):
    """Fetch only selected members. No arbitrary paths or unchecked overwrites."""
    prefix = "rgbd_bonn_static_close_far/"

    def copy(filename):
        entry = archive.getinfo(prefix + filename)
        if entry.file_size > 4 << 20:
            raise ValueError("unexpectedly large clip member")
        target = root / filename
        if not target.resolve().is_relative_to(root.resolve()):
            raise ValueError("archive path escapes destination")
        if target.exists():
            if target.stat().st_size != entry.file_size or crc32(target.read_bytes()) != entry.CRC:
                raise OSError("existing clip file differs from the archive")
            return
        data = archive.read(entry)  # ZipFile verifies CRC before the file is written.
        target.parent.mkdir(parents=True, exist_ok=True)
        with target.open("xb") as f:
            f.write(data)

    for name in ("groundtruth.txt", "depth.txt", "rgb.txt"):
        copy(name)
    rt, rgb = _images(root, "rgb")
    dt, depth = _images(root, "depth")
    for n, i in enumerate(CLIP):
        j = int(np.argmin(abs(dt - rt[i])))
        for stream, filename in (("rgb", rgb[i]), ("depth", depth[j])):
            if stream == "depth" and n % 4 == 3 and not audit:
                continue
            if not (filename.startswith(stream + "/") and filename.endswith(".png")
                    and all(c in "0123456789." for c in filename[len(stream)+1:-4])):
                raise ValueError("unexpected Bonn frame filename")
            copy(filename)


def _verify_scan(path):
    digest = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            digest.update(chunk)
    if path.stat().st_size != SCAN_BYTES or digest.hexdigest() != SCAN_SHA256:
        raise OSError("unexpected scan size or SHA-256, inspect cached file")


def fetch_bonn(root, scan, audit=False):
    """Opt-in HTTP GETs. Only selected clip files and the 1mm scan are requested."""
    root, scan = Path(root), Path(scan)
    if scan.suffix.lower() != ".zip":
        raise ValueError("--fetch requires a ZIP path for the 1mm scan")
    with _ZipRanges(IMAGES_URL, IMAGE_BYTES) as source, ZipFile(source) as archive:
        _extract_clip(archive, root, audit)
    if scan.exists():
        _verify_scan(scan)
        return
    scan.parent.mkdir(parents=True, exist_ok=True)
    partial = scan.with_name(scan.name + ".part")
    with partial.open("ab") as f:
        while f.tell() < SCAN_BYTES:
            start = f.tell()
            f.write(_get_range(SCAN_URL, SCAN_BYTES, start, min(start + (8 << 20), SCAN_BYTES)))
    _verify_scan(partial)
    partial.rename(scan)


def _matrix(q):
    """TUM quaternion xyzw to rotation."""
    norm = np.linalg.norm(q)
    if not np.isfinite(norm) or norm < 1e-12:
        raise ValueError("invalid quaternion")
    x, y, z, w = q / norm
    cross = np.array([[0., -z, y], [z, 0., -x], [-y, x, 0.]])
    return np.eye(3) + 2 * (w * cross + cross @ cross)


def camera_pose(gt, t):
    """Leica-world T_wc. Interpolate the marker frame before applying the lever arm."""
    if not (gt[0, 0] <= t <= gt[-1, 0]):
        raise ValueError("timestamp outside ground truth")
    j = max(1, int(np.searchsorted(gt[:, 0], t)))
    a, b = gt[j-1], gt[j]
    if not 0 < b[0] - a[0] < 0.1:
        raise ValueError("bad motion-capture interval")
    s = (t - a[0]) / (b[0] - a[0])
    R0, R1 = _matrix(a[4:]), _matrix(b[4:])
    R = ROS @ (R0 @ so3_exp(s * so3_log(R0.T @ R1))) @ ROS
    T = np.eye(4)
    T[:3, :3] = R @ R_MC
    T[:3, 3] = ROS @ ((1 - s) * a[1:4] + s * b[1:4]) + R @ TM[:3, 3]
    return T


def splat_z(buffer, points, intrinsics=K):
    """Accumulate nearest positive camera Z into an initially +inf buffer."""
    z = points[:, 2]
    good = (z > 0) & np.isfinite(points).all(axis=1)
    xyz = points[good]
    uv = np.rint((xyz @ intrinsics[:2].T) / xyz[:, 2:])
    h, w = buffer.shape
    inside = (uv[:, 0] >= 0) & (uv[:, 0] < w) & (uv[:, 1] >= 0) & (uv[:, 1] < h)
    u, v = uv[inside].astype(np.intp).T
    np.minimum.at(buffer, (v, u), xyz[inside, 2])


def align_depth(codes, rays, T_depth, T_rgb):
    """Already registered depth grid, transformed between its two sampling times."""
    ok = (codes > 0) & (codes < 65535)
    xyz = rays[ok] * (codes[ok, None] * (SCALE / 5000.))
    relative = np.linalg.solve(T_rgb, T_depth)
    out = np.full(codes.shape, np.inf, np.float32)
    splat_z(out, xyz @ relative[:3, :3].T + relative[:3, 3])
    out[~np.isfinite(out)] = 0
    return out


def scan_blocks(path, block=500_000):
    """Stream only XYZ from the published 7-column ASCII section or its cache."""
    if path.suffix == ".f32":
        points = np.memmap(path, dtype="<f4", mode="r")
        if points.size != COUNT * 3:
            raise ValueError("unexpected scan size")
        points = points.reshape(COUNT, 3)
        for i in range(0, COUNT, block):
            yield points[i:i+block]
        return
    with ZipFile(path) as archive:
        ply, = [f for f in archive.namelist() if f.lower().endswith(".ply")]
        with archive.open(ply) as f:
            header = []
            for _ in range(100):
                header.append(f.readline().strip())
                if header[-1] == b"end_header":
                    break
            if (header[-1] != b"end_header" or b"format ascii 1.0" not in header
                    or f"element vertex {COUNT}".encode() not in header):
                raise ValueError("expected Bonn ASCII 1mm section")
            for i in range(0, COUNT, block):
                n = min(block, COUNT - i)
                points = np.loadtxt(f, dtype=np.float32, max_rows=n, usecols=(0, 1, 2))
                if len(points) != n:
                    raise ValueError("truncated point cloud")
                yield points
            if f.read().strip():
                raise ValueError("unexpected trailing scan data")


def _images(root, key):
    lines = (root / (key + ".txt")).read_text(encoding="utf-8").splitlines()
    rows = np.asarray([line.split() for line in lines if line.strip() and not line.lstrip().startswith("#")])
    if rows.ndim != 2 or rows.shape[1] != 2:
        raise ValueError("malformed image index")
    times = rows[:, 0].astype(float)
    if not np.isfinite(times).all() or not np.all(np.diff(times) > 0):
        raise ValueError("non-monotone image times")
    return times, rows[:, 1]


def _depth_rays():
    import cv2
    y, x = np.indices((HEIGHT, WIDTH))
    xy = cv2.undistortPoints(np.stack((x, y), axis=-1).astype(float).reshape(-1, 1, 2),
                             K, DIST).reshape(HEIGHT, WIDTH, 2)
    return np.dstack((xy, np.ones_like(x)))


def audit_queries(root, output):
    """Compare a separate depth source with the frozen queries, without changing any mask."""
    import cv2
    root, output = Path(root), Path(output)
    gt = np.loadtxt(root / "groundtruth.txt")
    dep_t, dep_files = _images(root, "depth")
    seq = json.loads((output / "sequence.json").read_text(encoding="utf-8"))
    rays = _depth_rays()
    errors, total, hits = [], 0, 0
    for frame in seq["frames"]:
        if frame["role"] != "query":
            continue
        j = int(np.argmin(np.abs(dep_t - frame["timestamp"])))
        if abs(dep_t[j] - frame["timestamp"]) > 0.02:
            raise ValueError("no audit depth within 20 ms")
        code = cv2.imread(str(root / dep_files[j]), cv2.IMREAD_UNCHANGED)
        if code is None or code.shape != (HEIGHT, WIDTH) or code.dtype != np.uint16:
            raise ValueError("missing or invalid audit depth")
        z = align_depth(code, rays, camera_pose(gt, dep_t[j]), np.asarray(frame["T_wc"]))
        ref = np.load(output / frame["reference"], allow_pickle=False)
        total += ref.size
        hits += int(np.count_nonzero(ref > 0))
        errors.append((z - ref)[(z > 0) & (ref > 0)])
    if not errors or not any(len(e) for e in errors):
        raise ValueError("no common sensor and laser support")
    err = np.abs(np.concatenate(errors))
    return dict(query_pixels=total, laser_hits=hits, common_pixels=err.size,
                median_abs_m=float(np.median(err)), p95_abs_m=float(np.percentile(err, 95)),
                within_10cm=float(np.mean(err <= 0.10)))


def prepare(root, scan, output):
    """Build 24 map frames and eight interleaved external queries at 640x480."""
    import cv2
    root, scan, output = map(Path, (root, scan, output))
    gt = np.loadtxt(root / "groundtruth.txt")
    rgb_t, rgb_files = _images(root, "rgb")
    dep_t, dep_files = _images(root, "depth")
    if not np.all(np.diff(gt[:, 0]) > 0):
        raise ValueError("non-monotone ground truth")
    output.mkdir(parents=True, exist_ok=True)
    map_x, map_y = cv2.initUndistortRectifyMap(K, DIST, None, K, (WIDTH, HEIGHT), cv2.CV_32FC1)
    rays = _depth_rays()
    frames, queries, used = [], [], set()
    for n, i in enumerate(CLIP):
        t = float(rgb_t[i])
        T = camera_pose(gt, t)
        key = f"{i:04d}"
        rgb = cv2.imread(str(root / rgb_files[i]), cv2.IMREAD_COLOR)
        if rgb is None or rgb.shape != (HEIGHT, WIDTH, 3):
            raise ValueError(f"missing or invalid RGB at {key}")
        rect = cv2.remap(rgb, map_x, map_y, cv2.INTER_LINEAR)
        frame = dict(id=key, timestamp=t, rgb=key + "_rgb.png", K=K.tolist(), T_wc=T.tolist())
        if not cv2.imwrite(str(output / frame["rgb"]), rect):
            raise OSError("cannot save rectified image")
        if n % 4 == 3:
            frame.update(role="query", reference=key + "_leica.npy", reference_scale=1.0)
            queries.append((frame, T, np.full((HEIGHT, WIDTH), np.inf, np.float32)))
        else:
            j = int(np.argmin(np.abs(dep_t - t)))
            if abs(dep_t[j] - t) > 0.02 or j in used:
                raise ValueError("missing unique depth within 20 ms")
            used.add(j)
            depth = cv2.imread(str(root / dep_files[j]), cv2.IMREAD_UNCHANGED)
            if depth is None or depth.shape != (HEIGHT, WIDTH) or depth.dtype != np.uint16:
                raise ValueError(f"missing or invalid depth at {key}")
            aligned = align_depth(depth, rays, camera_pose(gt, dep_t[j]), T)
            frame.update(role="map", depth=key + "_z.npy", depth_scale=1.0,
                         depth_timestamp=float(dep_t[j]))
            np.save(output / frame["depth"], aligned)
        frames.append(frame)
    for block in scan_blocks(scan):
        for frame, T, ref in queries:
            # Scan coverage and visibility depend only on the scanner and query camera.
            camera = (block - T[:3, 3].astype(np.float32)) @ T[:3, :3].astype(np.float32)
            splat_z(ref, camera, K.astype(np.float32))
    for frame, _, ref in queries:
        ref[~np.isfinite(ref)] = 0
        if np.count_nonzero(ref) == 0:
            raise ValueError("empty Leica reference")
        np.save(output / frame["reference"], ref)
    seq = dict(name="bonn_static_close_far", reference_kind="leica_blk360_section_zbuffer",
               resolution_wh=[WIDTH, HEIGHT], pose_source="OptiTrack with official marker transform",
               depth_similarity_scale=SCALE, frames=frames)
    (output / "sequence.json").write_text(json.dumps(seq, indent=2) + "\n", encoding="utf-8")
    return seq


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("sequence", type=Path)
    parser.add_argument("scan", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--fetch", action="store_true", help="fetch the selected clip and official scan via HTTPS")
    parser.add_argument("--audit", action="store_true", help="also compare withheld RGB-D to the frozen scan")
    args = parser.parse_args()
    if args.fetch:
        fetch_bonn(args.sequence, args.scan, args.audit)
    prepare(args.sequence, args.scan, args.output)
    if args.audit:
        print(json.dumps(audit_queries(args.sequence, args.output), indent=2))
