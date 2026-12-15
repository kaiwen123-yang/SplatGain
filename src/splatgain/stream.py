"""Causal RGB-D stream. No supplied poses, map/query split or reference images."""
from dataclasses import dataclass
from pathlib import Path
import argparse
import json

import cv2
import numpy as np

from .odometry import Observation, Tracker, motion, project, refine_depth, transform, xyz
from .real.sequence import Frame
from .seedmap import SeedMap


@dataclass(frozen=True)
class SensorFrame:
    uid: str
    time: float
    K: np.ndarray
    rgb: np.ndarray | None     # H x W x 3 normalized RGB
    depth: np.ndarray | None   # registered optical-axis depth in metres


def read_frames(records, root):
    """Consume JSONL records one at a time. Reject extraneous supervision fields."""
    root = Path(root).resolve()
    def read(name, color):
        path = (root/name).resolve()
        if not path.is_relative_to(root):
            raise ValueError("asset outside sensor root")
        if path.suffix.lower()==".npy":
            return np.load(path, allow_pickle=False)
        from PIL import Image
        with Image.open(path) as image:
            return np.asarray(image.convert("RGB") if color else image)
    for line in records:
        d = json.loads(line)
        if set(d)!={"id","timestamp","K","rgb","depth","depth_scale"}:
            raise ValueError("expected sensor fields only")
        scale = float(d["depth_scale"])
        if not np.isfinite(scale) or scale<=0:
            raise ValueError("invalid depth scale")
        rgb, z = None, None
        if d["rgb"] is not None:
            raw = read(d["rgb"],True)
            if raw.dtype!=np.uint8:
                raise ValueError("expected uint8 RGB")
            rgb = np.asarray(raw,dtype=np.float32)/255.
        if d["depth"] is not None:
            z = np.asarray(read(d["depth"],False),dtype=np.float32)/scale
            z[(z<=0) | ~np.isfinite(z)] = 0.
        yield SensorFrame(str(d["id"]),float(d["timestamp"]),np.array(d["K"],float),rgb,z)


def wide_match(a, b):
    """Short-gap recovery against the last accepted RGB-D reference."""
    info = {"method":"sift", "inliers":0, "matches":0}
    def reject(cause):
        return None, dict(info,status=cause)
    detector = cv2.SIFT_create(nfeatures=1400)
    keys, da = detector.detectAndCompute(a.gray,(a.z>0).astype(np.uint8))
    target, db = detector.detectAndCompute(b.gray,None)
    if min(len(keys),len(target))<16:
        return reject("few_features")
    matcher = cv2.BFMatcher(cv2.NORM_L2)
    def ratio(x,y):
        return {i.queryIdx:i.trainIdx for i,j in matcher.knnMatch(x,y,k=2) if i.distance<.75*j.distance}
    ab,ba = ratio(da,db),ratio(db,da)
    pairs = [(i,j) for i,j in ab.items() if ba.get(j)==i]
    info["matches"] = len(pairs)
    if len(pairs)<16:
        return reject("few_matches")
    p = np.array([keys[i].pt for i,j in pairs])
    q = np.array([target[j].pt for i,j in pairs])
    x,y = np.rint(p).astype(int).T
    h,w = a.z.shape
    valid = (x>=0)&(x<w)&(y>=0)&(y<h)
    x,y,p,q = x[valid],y[valid],p[valid],q[valid]
    z = a.z[y,x]
    points, q = xyz(p[z>0],z[z>0],a.K),q[z>0]
    info["matches"] = len(points)
    if len(points)<16:
        return reject("few_depth_matches")
    ok, rot, tra, subset = cv2.solvePnPRansac(
        points,q,b.K,None,iterationsCount=300,reprojectionError=2.5,
        confidence=.999,flags=cv2.SOLVEPNP_EPNP)
    if not ok:
        return reject("pnp")
    idx = subset.ravel()
    info["inliers"] = len(idx)
    if len(idx)<16 or len(idx)<.35*len(points):
        return reject("few_inliers")
    points, q = points[idx],q[idx]
    if np.linalg.svd(q-q.mean(0),compute_uv=False)[1]<10*np.sqrt(len(q)):
        return reject("narrow_support")
    rot,tra = cv2.solvePnPRefineLM(points,q,b.K,None,rot,tra)
    T = motion(tra,rot)
    if not np.isfinite(T).all() or transform(points,T)[:,2].min()<=.05:
        return reject("cheirality")
    T, info["dense"] = refine_depth(a,b,T,points,q)
    pc = transform(points,T)
    if not np.isfinite(pc).all() or pc[:,2].min()<=.05:
        return reject("invalid_refinement")
    info["median_px"] = float(np.median(np.linalg.norm(project(pc,b.K)-q,axis=1)))
    # A descriptor match alone does not verify the measured target surface.
    tx,ty = np.rint(q).astype(int).T
    h,w = b.z.shape
    valid = (tx>=0)&(tx<w)&(ty>=0)&(ty<h)
    z = b.z[ty[valid],tx[valid]]
    err = np.abs(z-pc[valid,2])[z>0]
    info["depth_verified"] = int((err<=.08).sum())
    if info["median_px"]>1.5 or len(err)<8 or info["depth_verified"]<.6*len(err):
        return reject("inconsistent_geometry")
    return T, dict(info,status="accepted")


class RGBDStream:
    """Track full-size camera frames and fuse a calibrated lattice after acceptance."""
    def __init__(self, recovery=True, *, stride=16, max_additions=48):
        if type(stride) is not int or not 1 <= stride <= 16:
            raise ValueError("stride must be an integer from 1 to 16")
        self.stride = stride
        self.tracker = Tracker(refine=True)
        self.mapper = SeedMap(max_additions=max_additions)
        self.recovery = bool(recovery)
        self.gap = 0
        self.time = -np.inf
        self.inputs = 0

    def push(self, f: SensorFrame):
        if not isinstance(f,SensorFrame) or not np.isfinite(f.time) or f.time<=self.time:
            raise ValueError("expected a strictly later sensor frame")
        if (f.K.shape!=(3,3) or not np.isfinite(f.K).all() or not np.allclose(f.K[2],[0,0,1])
                or min(f.K[0,0],f.K[1,1])<=0 or f.K[0,1] or f.K[1,0]):
            raise ValueError("expected rectified RGB-D intrinsics")
        row = dict(uid=f.uid, timestamp=f.time, pose=None, gap_before=self.gap, committed=False)
        def skip(cause):
            self.time = f.time
            self.inputs += 1
            self.gap += 1
            return dict(row,status=cause)
        if f.rgb is None:
            return skip("missing_both" if f.depth is None else "missing_rgb")
        if f.depth is None:
            return skip("missing_depth")
        if (f.depth.ndim!=2 or min(f.depth.shape)<16 or not np.isfinite(f.rgb).all()
                or f.rgb.min()<0 or f.rgb.max()>1):
            raise ValueError("expected normalized RGB and registered depth")
        obs = Observation.from_rgbd(f.time,f.K,f.rgb,f.depth)
        if np.count_nonzero(obs.z)<16:
            return skip("no_depth")
        if np.ptp(obs.gray)==0:
            return skip("flat_color")
        if self.tracker.reference is not None and obs.z.shape!=self.tracker.reference.z.shape:
            raise ValueError("sensor resolution changed")
        pose, row["local"] = self.tracker.push(obs)
        if pose is None and self.recovery:
            T,row["wide"] = wide_match(self.tracker.reference,obs)
            if T is not None:
                pose = self.tracker.pose @ np.linalg.inv(T)
                self.tracker.reference = obs
                self.tracker.pose = pose.copy()
        if pose is None:
            return skip("lost")
        K = np.array(f.K,float)
        s = self.stride
        start = (s-1)//2
        K[:2,2] -= start
        K[:2] /= s
        frame = Frame(f.uid,f.time,K,pose,f.rgb[start::s,start::s],f.depth[start::s,start::s])
        row["map"] = self.mapper.update(frame)
        self.time = f.time
        self.inputs += 1
        self.gap = 0
        mode = "wide" if "wide" in row else row["local"]["status"]
        return dict(row,status=mode,pose=pose.tolist(),committed=True)

    def save(self, folder):
        """Snapshot contains private last-reference sensor arrays. Keep it local."""
        path = Path(folder)
        path.mkdir(parents=True, exist_ok=False)
        self.mapper.save(path/"map.npz")
        ref = self.tracker.reference
        data = {} if ref is None else dict(K=ref.K,gray=ref.gray,z=ref.z,ref_time=ref.time)
        with (path/"tracking.npz").open("xb") as stream:
            np.savez(stream, **data, version=2, stride=self.stride, recovery=self.recovery, gap=self.gap,
                     time=self.time, inputs=self.inputs, pose=self.tracker.pose,
                     tracked_time=self.tracker.time, map_hash=self.mapper.fingerprint)

    @classmethod
    def load(cls, folder):
        path = Path(folder)
        with np.load(path/"tracking.npz",allow_pickle=False) as d:
            version = d["version"].item()
            if version not in (1,2):
                raise ValueError("unknown stream checkpoint")
            out = cls(bool(d["recovery"].item()),stride=16 if version==1 else d["stride"].item())
            out.mapper = SeedMap.load(path/"map.npz")
            if out.mapper.fingerprint!=d["map_hash"].item():
                raise ValueError("wrong stream checkpoint or mismatched map")
            out.gap = int(d["gap"].item())
            out.inputs = int(d["inputs"].item())
            out.time = float(d["time"].item())
            out.tracker.pose = d["pose"]
            out.tracker.time = float(d["tracked_time"].item())
            if "ref_time" in d:
                out.tracker.reference = Observation(float(d["ref_time"].item()),d["K"],d["gray"],d["z"])
        return out


def render_current(stream, sensor, backend):
    """Return the current camera's RGB, depth moment, opacity and surface depth."""
    if stream.tracker.reference is None or stream.mapper.last_time!=sensor.time:
        raise ValueError("no accepted update at this timestamp")
    field = {k:v.numpy() for k,v in vars(stream.mapper.field).items()}
    return backend(field,sensor.K,stream.tracker.pose,sensor.depth.shape)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--input",type=Path,required=True)
    p.add_argument("--root",type=Path,required=True)
    p.add_argument("--output",type=Path,required=True)
    p.add_argument("--resume",type=Path)
    p.add_argument("--stride",type=int)
    p.add_argument("--max-additions",type=int)
    p.add_argument("--render",choices=("cpu","cuda"),help="Linux/WSL tiled RGB and surface export")
    args = p.parse_args()
    cv2.setNumThreads(1)
    cv2.setRNGSeed(2407)
    if args.resume and (args.stride is not None or args.max_additions is not None):
        p.error("resume uses the checkpoint stride and quota")
    stream = (RGBDStream.load(args.resume) if args.resume else
              RGBDStream(stride=16 if args.stride is None else args.stride,
                         max_additions=48 if args.max_additions is None else args.max_additions))
    if args.render:
        from .tiled import Tiled
        from PIL import Image
        backend = Tiled(args.render)
    args.output.mkdir(parents=True,exist_ok=False)
    with args.input.open(encoding="utf8") as records, (args.output/"trajectory.jsonl").open(
            "x",encoding="utf8",newline="") as target:
        for frame in read_frames(records,args.root):
            row = stream.push(frame)
            if args.render and row["committed"]:
                im,_,stats = render_current(stream,frame,backend)
                name = f"{stream.inputs:06d}"
                Image.fromarray(np.rint(np.clip(im[...,:3],0,1)*255).astype(np.uint8)).save(
                    args.output/(name+"_rgb.png"))
                np.save(args.output/(name+"_depth.npy"),im[...,5].astype(np.float32),allow_pickle=False)
                row.update(render_ms=stats["total_ms"],image=name)
            target.write(json.dumps(row,allow_nan=False)+"\n")
            target.flush()
    stream.save(args.output/"state")
    print(stream.inputs,stream.mapper.frames,stream.mapper.fingerprint)


if __name__=="__main__":
    main()
