"""Linux libpng row reader for mapping, with the original frame conversion."""
import ctypes as ct
from functools import lru_cache
from hashlib import sha256
import os
from pathlib import Path
import struct
import subprocess

import numpy as np

from ..real.sequence import Sequence


def compile_decoder(build_dir="work/build") -> Path:
    src = Path(__file__).with_suffix(".cpp")
    cache = Path(build_dir).resolve()
    cache.mkdir(exist_ok=True, parents=True)
    binary = cache / ("png_grid_" + sha256(src.read_bytes()).hexdigest()[:16] + ".so")
    if not binary.exists():
        tmp = binary.with_suffix(f".{os.getpid()}.so")
        subprocess.run([os.getenv("CXX", "g++"), "-std=c++17", "-O3", "-fPIC", "-shared",
                        str(src), "-lpng", "-o", str(tmp)], check=True)
        tmp.replace(binary)
    return binary


@lru_cache(maxsize=1)
def _decoder():
    fn = ct.CDLL(str(compile_decoder())).read_grid
    fn.argtypes = [ct.c_int, ct.c_uint, ct.c_uint, ct.c_int, ct.c_int, ct.c_int,
                   ct.c_uint, ct.c_void_p, ct.c_size_t]
    fn.restype = ct.c_int
    return fn


def read_png(path, stride, *, rgb):
    """Return a decimated integer array and the original (height, width)."""
    if not isinstance(stride, int) or not 1 <= stride <= 2**31 - 1:
        raise ValueError("Invalid stride")
    offset = (stride - 1) // 2
    with open(path, "rb", buffering=0) as fp:
        header = fp.read(29)
        if len(header) != 29 or header[:16] != b"\x89PNG\r\n\x1a\n\x00\x00\x00\rIHDR":
            raise ValueError("Invalid PNG header")
        w, h, bits, color, _, _, interlaced = struct.unpack(">IIBBBBB", header[16:])
        if min(w, h) <= offset or w * h > 100_000_000 or interlaced:
            raise ValueError("Unsupported dimensions, stride or interlaced PNG")
        if not rgb and (color != 0 or bits not in (8, 16)):
            raise ValueError("Depth PNG must be 8- or 16-bit grayscale")
        shape = (1 + (h - offset - 1) // stride, 1 + (w - offset - 1) // stride)
        dtype = np.uint16 if not rgb and bits == 16 else np.uint8
        grid = np.empty(shape + ((3,) if rgb else ()), dtype=dtype)
        fp.seek(0)
        status = _decoder()(fp.fileno(), w, h, bits, color, int(rgb), stride,
                            grid.ctypes.data, grid.nbytes)
        if status:
            raise ValueError(f"PNG scanline decoder error {status}")
    return grid, (h, w)


class StreamSequence(Sequence):
    """Use the integer grid reader for map frames only. Queries keep B1 semantics."""

    def _sample(self, path, rgb):
        if path.suffix.lower() == ".png":
            return read_png(path, self.stride, rgb=rgb)
        if path.suffix.lower() == ".npy":
            data = np.load(path, mmap_mode="r", allow_pickle=False)
            if data.ndim != (3 if rgb else 2):
                raise ValueError("Invalid array shape for channel")
            s = self.stride
            start = (s - 1) // 2
            return data[start::s, start::s], data.shape[:2]
        raise ValueError("StreamSequence requires PNG or NPY map inputs")

    def _read(self, rec, query):
        if query:
            return super()._read(rec, True)
        if rec["role"] != "map":
            raise ValueError("Role mismatch")
        scale = float(rec["depth_scale"])
        rgb, ref_shape = self._sample(self.file(rec["rgb"]), True)
        z, shape = self._sample(self.file(rec["depth"]), False)
        if (ref_shape != shape or z.ndim != 2 or rgb.shape != z.shape + (3,)
                or rgb.dtype != np.uint8 or not np.isfinite(scale) or scale <= 0):
            raise ValueError("Require registered uint8 RGB and 2D optical-axis depth")
        return self._frame(rec, rgb, z, scale)
