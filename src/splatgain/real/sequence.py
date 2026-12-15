"""Manifest and modality separation for small real RGB-D sequences."""
from dataclasses import dataclass
from hashlib import sha256
import json
from pathlib import Path
import numpy as np


def digest(*arrays):
    h = sha256()
    for a in arrays:
        v = np.ascontiguousarray(a)
        h.update(f"{v.dtype.str}:{v.shape}|".encode())
        h.update(v.tobytes())
    return h.hexdigest()


@dataclass(frozen=True)
class Frame:
    uid: str
    time: float
    K: np.ndarray
    pose: np.ndarray
    rgb: np.ndarray
    depth: np.ndarray
    mask: np.ndarray | None = None

    @property
    def size(self):
        return self.depth.shape

    @property
    def fingerprint(self):
        return digest(self.K, self.pose, self.rgb, self.depth,
                      np.empty(0) if self.mask is None else self.mask)


class Sequence:
    def __init__(self, path, stride=4):
        self.path = Path(path).resolve()
        self.root = self.path.parent
        raw = self.path.read_bytes()
        self.sha = sha256(raw).hexdigest()
        self.info = json.loads(raw.decode("utf-8-sig"))
        self.name = self.info["name"]
        if not self.info.get("reference_kind") or not isinstance(stride, int) or stride < 1:
            raise ValueError("reference_kind and positive integer stride required")
        self.stride = stride
        self.maps, self.queries = [], []
        ids, assets = set(), {}
        last = -np.inf
        for rec in self.info["frames"]:
            uid, time, role = str(rec["id"]), float(rec["timestamp"]), rec["role"]
            if not uid or uid in ids or not np.isfinite(time) or time <= last:
                raise ValueError("Frame ID or chronology violation")
            if role not in ("map", "query"):
                raise ValueError("Unknown frame role")
            ids.add(uid)
            last = time
            for key in ("rgb", "depth" if role == "map" else "reference"):
                src = self.file(rec[key])
                if src in assets and assets[src] != role:
                    raise ValueError("Cross-split file reuse")
                assets[src] = role
            (self.maps if role == "map" else self.queries).append(rec)
        if not self.maps or not self.queries:
            raise ValueError("Need separate map and query streams")

    def file(self, name):
        p = (self.root / name).resolve()
        if not p.is_relative_to(self.root):
            raise ValueError("Asset escapes sequence root")
        return p

    def _read(self, rec, query):
        if rec["role"] != ("query" if query else "map"):
            raise ValueError("Role mismatch")
        def channel(key):
            p = self.file(rec[key])
            if p.suffix.lower() == ".npy":
                return np.load(p, allow_pickle=False)
            from PIL import Image
            with Image.open(p) as im:
                return np.asarray(im.convert("RGB") if key == "rgb" else im)
        raw_key = "reference" if query else "depth"
        scale = float(rec[raw_key + "_scale"])
        rgb, z = channel("rgb"), channel(raw_key)
        if (z.ndim != 2 or rgb.shape != z.shape + (3,) or rgb.dtype != np.uint8
                or not np.isfinite(scale) or scale <= 0):
            raise ValueError("Require registered uint8 RGB and 2D optical-axis depth")
        # Decimate all channels at *the same* integer pixel. No interpolation at edges.
        s = self.stride
        offset = (s - 1) // 2
        idx = np.s_[offset::s, offset::s]
        mask = None
        if query and rec.get("mask"):
            full_mask = channel("mask")
            if full_mask.shape != channel(raw_key).shape:
                raise ValueError("Bad mask registration")
            mask = full_mask[idx] > 0
        return self._frame(rec, rgb[idx], z[idx], scale, mask)

    def _frame(self, rec, rgb, z, scale, mask=None):
        s = self.stride
        offset = (s - 1) // 2
        rgb = np.ascontiguousarray(rgb, dtype=np.float32) / 255.
        z = np.ascontiguousarray(z, dtype=np.float32) / scale
        if not z.size:
            raise ValueError("Stride larger than field of view")
        z[(~np.isfinite(z)) | (z <= 0)] = 0.
        K, T = np.asarray(rec["K"], float), np.asarray(rec["T_wc"], float)
        if (K.shape != (3, 3) or not np.isfinite(K).all() or min(K[0, 0], K[1, 1]) <= 0
                or not np.allclose(K[2], [0, 0, 1]) or abs(K[1, 0]) > 1e-8
                or T.shape != (4, 4) or not np.isfinite(T).all()
                or not np.allclose(T[3], [0, 0, 0, 1]) or np.linalg.det(T[:3, :3]) < 0
                or not np.allclose(T[:3, :3].T @ T[:3, :3], np.eye(3), atol=1e-5)):
            raise ValueError("Invalid calibration or non-rigid camera")
        K[:2, 2] -= offset
        K[:2] /= s
        return Frame(str(rec["id"]), float(rec["timestamp"]), K, T, rgb, z, mask)

    def mapping(self):
        return [self._read(r, False) for r in self.maps]

    def scoring(self):
        return [self._read(r, True) for r in self.queries]
