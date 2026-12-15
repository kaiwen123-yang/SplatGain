"""Build/load the WSL/Linux reference renderer. CPU training is deterministic."""
import ctypes as ct
from hashlib import sha256
from pathlib import Path
import os
import shutil
import subprocess

import numpy as np


def compile_renderer(device="cpu", build_dir="work/build"):
    if device == "fast_cpu":
        device = "cpu"
    if device not in ("cpu", "cuda"):
        raise ValueError("expected cpu, fast_cpu or cuda")
    src = Path(__file__).with_name("raster.cu")
    cache = Path(build_dir).resolve()
    cache.mkdir(parents=True, exist_ok=True)
    target = cache / ("raster_" + device + "_" + sha256(src.read_bytes()).hexdigest()[:16] + ".so")
    if not target.exists():
        if device == "cuda":
            cuda = shutil.which("nvcc") or "/usr/local/cuda/bin/nvcc"
            cmd = [cuda, "-arch=native", "--fmad=false", "-Xcompiler=-fPIC"]
        else:
            cmd = [os.getenv("CXX", "g++"), "-x", "c++", "-ffp-contract=off", "-fPIC"]
        partial = target.with_suffix(f".{os.getpid()}.so")
        subprocess.run([*cmd, "-std=c++17", "-shared", "-O3", str(src), "-o", str(partial)],
                       check=True)
        partial.replace(target)
    return target


class Renderer:
    def __init__(self, device="cpu", q=.5, build_dir="work/build"):
        self.device = device
        if not 0 < q < 1:
            raise ValueError("q must be in (0,1)")
        self.q = q
        path = compile_renderer(device, build_dir)
        self.lib = ct.CDLL(str(path))
        self.lib.raster.argtypes = ([ct.c_int] * 3 + [ct.c_void_p] * 3 +
                                   [ct.c_float] + [ct.c_void_p] * 3 + [ct.c_int])
        self.lib.raster.restype = ct.c_int

    def __call__(self, points, K, pose, size, target=None):
        h, w = map(int, size)
        pts = np.ascontiguousarray(points, dtype=np.float32)
        K, pose = [np.ascontiguousarray(a, dtype=np.float64) for a in (K, pose)]
        if (pts.ndim != 2 or pts.shape[1] != 8 or K.shape != (3, 3) or pose.shape != (4, 4)
                or not 0 < w*h <= 16000000 or min(h, w) <= 0
                or not all(np.isfinite(x).all() for x in (pts, K, pose))
                or (pts[:, 3] <= 0).any() or (pts[:, 7] <= 0).any() or (pts[:, 7] >= 1).any()
                or (pts[:, 4:7] < 0).any() or (pts[:, 4:7] > 1).any()):
            raise ValueError("expected valid camera and N x 8 XYZ,sigma,RGB,opacity")
        out = np.empty((h, w, 5), np.float32)
        grad = None
        if target is not None:
            target = np.ascontiguousarray(target, dtype=np.float32)
            if target.shape != (h, w, 3) or not np.isfinite(target).all():
                raise ValueError("invalid RGB target")
            grad = np.zeros((len(pts), 4), dtype=np.float64)
        ptr = lambda a: a.ctypes.data if a is not None else None
        mode = -1 if self.device == "fast_cpu" else int(self.device == "cuda" and grad is None)
        rc = self.lib.raster(w, h, len(pts), ptr(pts), ptr(K), ptr(pose), self.q, ptr(out),
                             ptr(target), ptr(grad), mode)
        if rc:
            raise RuntimeError(f"renderer failed with status {rc}")
        out[..., :4] = np.clip(out[..., :4], 0., 1.)
        return out, grad
