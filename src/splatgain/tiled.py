"""FP64 tiled RGB-D reference. CPU projection, CPU or CUDA raster, CPU pullback.

The API takes the same fields as Gaussians as a dict of NumPy arrays.
K and T_wc follow the real.sequence.Frame convention. No PyTorch dependency.
"""
import ctypes as ct
from hashlib import sha256
import os
from pathlib import Path
import shutil
import subprocess
from time import perf_counter_ns

import numpy as np

NAMES = ("in_view", "cull_ms", "sort_ms", "bins_ms", "tile_references", "device_bytes",
         "allocate_ms", "upload_ms", "raster_ms", "download_ms", "release_ms")


def compile_tiled(device="cpu", build_dir="work/s1/tile_build"):
    if device not in ("cpu", "cuda"):
        raise ValueError("expected cpu or cuda")
    src = Path(__file__).with_suffix(".cu")
    folder = Path(build_dir).resolve()
    folder.mkdir(parents=True, exist_ok=True)
    if device == "cuda":
        compiler = shutil.which("nvcc") or "/usr/local/cuda/bin/nvcc"
        cmd = [compiler, "-arch=native", "--fmad=false", "-Xcompiler=-fPIC"]
        arch = subprocess.check_output(["nvidia-smi", "--query-gpu=compute_cap", "--format=csv,noheader"])
    else:
        compiler = os.environ.get("CXX", "g++")
        cmd = [compiler, "-x", "c++", "-ffp-contract=off", "-fPIC"]
        arch = b""
    flags = ["-O3", "-shared", "-std=c++17"]
    version = subprocess.check_output([compiler, "--version"])
    key = sha256(src.read_bytes()+version+arch+repr(cmd+flags).encode()).hexdigest()[:20]
    target = folder/f"{device}_{key}.so"
    if not target.exists():
        temp = target.with_suffix(f".{os.getpid()}.so")
        subprocess.run([*cmd, *flags, str(src), "-o", str(temp)], check=True)
        temp.replace(target)
    return target


def project(field, K, T_wc, *, blur_var=.09):
    if not np.isfinite(blur_var) or blur_var <= 0:
        raise ValueError("projection blur variance must be finite and positive")
    K, T = np.asarray(K, float), np.asarray(T_wc, float)
    if (K.shape != (3,3) or T.shape != (4,4) or not np.isfinite(K).all()
            or not np.isfinite(T).all() or min(K[0,0],K[1,1])<=0 or K[0,1] or K[1,0]
            or not np.allclose(K[2],[0,0,1]) or not np.allclose(T[3],[0,0,0,1])
            or not np.allclose(T[:3,:3].T@T[:3,:3], np.eye(3), atol=1.e-5)
            or np.linalg.det(T[:3,:3])<=0):
        raise ValueError("expected rectified K and rigid T_wc")
    ids = np.asarray(field["ids"])
    n = len(ids)
    if ids.shape != (n,) or ids.dtype != np.int64 or np.unique(ids).size != n:
        raise ValueError("expected unique int64 ids")
    shapes = dict(center=(n,3), orientation=(n,3,3), log_scale=(n,3), opacity_logit=(n,), rgb=(n,3))
    fields = {k:np.asarray(field[k], float) for k in shapes}
    if any(v.shape != shapes[k] or not np.isfinite(v).all() for k,v in fields.items()):
        raise ValueError("invalid Gaussian fields")
    R = T[:3,:3].T
    p = (fields["center"]-T[:3,3]) @ R.T
    keep = np.flatnonzero(p[:,2]>.05)
    p = p[keep]
    z = p[:,2]
    axes = (R @ fields["orientation"][keep])*np.exp(fields["log_scale"][keep,None,:])
    fx,fy = K[0,0],K[1,1]
    J = np.zeros((len(p), 2, 3))
    J[:,0,0], J[:,1,1] = fx/z, fy/z
    J[:,:,2] = -p[:,:2]*[fx,fy]/z[:,None]**2
    L = J @ axes
    S = L @ L.swapaxes(1,2) + blur_var*np.eye(2)
    uv = p[:,:2]*[fx,fy]/z[:,None] + K[:2,2]
    alpha = np.exp(-np.logaddexp(0., -fields["opacity_logit"][keep]))
    screen = np.column_stack((uv,z,S[:,0,0],S[:,0,1],S[:,1,1],alpha,fields["rgb"][keep]))
    if not np.isfinite(screen).all():
        raise ValueError("invalid projection")
    return np.ascontiguousarray(screen), ids[keep], (p, J, L, axes, keep, R, n)


def pullback(context, grad):
    """Map screen derivative back to 3D axes and one shared left camera twist."""
    p, J, L, axes, keep, R, n = context
    dS = grad[:, [3,4,4,5]].reshape(-1,2,2).copy()
    dS[:,0,1] *= .5
    dS[:,1,0] *= .5
    dL = 2*dS @ L
    dJ = dL @ axes.swapaxes(1,2)
    dA = J.swapaxes(1,2) @ dL
    dp = (J.swapaxes(1,2) @ grad[:,:2,None])[...,0]
    z = p[:,2]
    dp[:,0] -= dJ[:,0,2]*J[:,0,0]/z
    dp[:,1] -= dJ[:,1,2]*J[:,1,1]/z
    dp[:,2] += grad[:,2] - (dJ[:,0,0]*J[:,0,0] + dJ[:,1,1]*J[:,1,1]
                          + 2*(dJ[:,:,2]*J[:,:,2]).sum(1))/z
    torque = np.cross(axes.swapaxes(1,2), dA.swapaxes(1,2)).sum(1)
    result = dict(pose=np.r_[dp.sum(0),(np.cross(p,dp)+torque).sum(0)])
    for key, arr in dict(center=dp @ R, rotation=torque @ R, log_scale=(axes*dA).sum(1),
                         opacity_logit=grad[:,6], rgb=grad[:,7:]).items():
        result[key] = np.zeros((n,*arr.shape[1:]))
        result[key][keep] = arr
    return result


class Tiled:
    def __init__(self, device="cpu", build_dir="work/s1/tile_build", *, blur_var=.09):
        self.blur_var = float(blur_var)
        self.path = compile_tiled(device,build_dir)
        self.device = device
        self.fn = ct.CDLL(str(self.path)).render_tiled
        self.fn.argtypes = [ct.c_int]*3+[ct.c_void_p]*6+[ct.c_int]
        self.fn.restype = ct.c_int

    def __call__(self, field, K, T_wc, size, upstream=None):
        """Return [RGB, depth moment, opacity, hard depth], VJP, and host timings.

        The optional upstream tensor has shape [H,W,5]. Hard depth is not differentiated.
        'rotation' is a world-frame left perturbation, 'pose' a camera-frame left
        perturbation of T_cw in [translation, rotation] order, not a derivative of T_wc.
        """
        start = perf_counter_ns()
        h,w = map(int,size)
        if min(w,h)<=0 or h*w>16_000_000:
            raise ValueError("invalid image size")
        data, ids, ctx = project(field,K,T_wc,blur_var=self.blur_var)
        projection = (perf_counter_ns()-start)/1.e6
        g = None
        if upstream is not None:
            upstream = np.ascontiguousarray(upstream, float)
            if upstream.shape != (h,w,5) or not np.isfinite(upstream).all():
                raise ValueError("expected finite H x W x 5 upstream")
            g = np.zeros_like(data)
        out = np.empty((h,w,6))
        metrics = np.zeros(len(NAMES))
        arrays = (data,ids,out,upstream,g,metrics)
        status = self.fn(w,h,len(data),*(x.ctypes.data if x is not None else None for x in arrays),
                         int(self.device=="cuda"))
        if status:
            raise RuntimeError(f"tiled renderer status {status}")
        before = perf_counter_ns()
        grad = None if g is None else pullback(ctx,g)
        end = perf_counter_ns()
        stats = dict(zip(NAMES,metrics.tolist()), projection_ms=projection, post_ms=(end-before)/1.e6,
                     total_ms=(end-start)/1.e6, front=len(data))
        return out, grad, stats
