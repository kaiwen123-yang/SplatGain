"""ETH3D SLAM training archives. Frames 8k are scheduled writes. Frames 8k+4 are held out."""
from dataclasses import dataclass
from pathlib import Path
import io
import zipfile
import json
from hashlib import sha256
import cv2
import numpy as np
from scipy.spatial.transform import Rotation,Slerp

from experiments.eth_input import path,FILES,ROOT,PUB,read,publish,digest

VIEWS = ("known","sensor")


def sampled(K,shape,h=120,w=160):
    """Complete image, centre-aligned nearest rays, no TUM-specific calibration."""
    height,width = shape
    if min(h,w,height,width)<1 or K.shape!=(3,3):
        raise ValueError("invalid image or camera")
    out = K.copy().astype(float)
    factor = np.array([w/width,h/height])
    out[:2,:2] *= factor[:,None]
    out[:2,2] = (out[:2,2]+.5)*factor-.5
    y = np.minimum(((np.arange(h)+.5)*height/h).astype(int),height-1)
    x = np.minimum(((np.arange(w)+.5)*width/w).astype(int),width-1)
    return out,(y[:,None],x[None])


def references(poses,times,*,max_gap=.030001):
    if (poses.ndim!=2 or poses.shape[1]!=8 or not np.isfinite(poses).all() or
        not (np.diff(poses[:,0])>0.).all() or max_gap<=0.):
        raise ValueError("wrong ground truth")
    stamp = poses[:,0]
    j = np.searchsorted(stamp,times)
    hi = j.clip(1,len(stamp)-1)
    lo = hi-1
    accepted = (times>=stamp[0])&(times<=stamp[-1])
    accepted &= ((stamp[hi]-stamp[lo]<=max_gap)|(stamp[hi]==times)|(stamp[lo]==times))
    pos = np.flatnonzero(accepted)
    f = times[pos]
    output = np.tile(np.eye(4),(len(f),1,1))
    if len(f):
        output[:,:3,:3] = Slerp(stamp,Rotation.from_quat(poses[:,4:]))(f).as_matrix()
        output[:,:3,3] = np.stack([np.interp(f,stamp,c) for c in poses[:,1:4].T],1)
    return {int(i):p for i,p in zip(pos,output,strict=True)}


def sfm_references(poses, times, *, tolerance=.0001):
    """Associate per-image SfM records by a unique near-identical stamp; never bridge a gap."""
    if (poses.ndim != 2 or poses.shape[1] != 8 or not len(poses) or
            not np.isfinite(poses).all() or not (np.diff(poses[:, 0]) > 0.).all()
            or times.ndim != 1 or not len(times) or not np.isfinite(times).all()
            or not (np.diff(times) > 0.).all() or not 0 < tolerance <= .0001):
        raise ValueError("bad per-image clock")
    lo = np.searchsorted(times, poses[:, 0]-tolerance, side="left")
    hi = np.searchsorted(times, poses[:, 0]+tolerance, side="right")
    if not np.all(hi-lo == 1) or len(np.unique(lo)) != len(poses):
        raise ValueError("missing or ambiguous image for a provided SfM pose")
    values = np.tile(np.eye(4), (len(poses), 1, 1))
    values[:, :3, :3] = Rotation.from_quat(poses[:, 4:]).as_matrix()
    values[:, :3, 3] = poses[:, 1:4]
    return dict(zip(lo.tolist(), values, strict=True))


class Video:
    def __init__(self,name):
        self.name = name
        self.files = {}
        paths = [path(name,k) for k in ("mono","rgbd")]
        for p,size in zip(paths,FILES[name][1:],strict=True):
            if not p.is_file() or not p.stat().st_size==size:
                raise ValueError("incomplete pair of checked archives")
        self.mono,self.depth = map(zipfile.ZipFile,paths)
        self.component_sha = [digest(q) for q in paths]
        def lines(file,k):
            return [s.split() for s in file.read(name+"/"+k+".txt").decode("ascii").splitlines()
                    if s.strip() and not s.startswith("#")]
        self.schedule = lines(self.depth,"associated")
        assert len(self.schedule)==FILES[name][0]
        assert [q[:2] for q in self.schedule]==lines(self.mono,"rgb")
        assert [q[2:] for q in self.schedule]==lines(self.depth,"depth")
        assert all(t==u and Path(rgb).name==Path(z).name for t,rgb,u,z in self.schedule)
        self.times = np.array([float(q[0]) for q in self.schedule])
        assert np.all(np.diff(self.times)>0.)
        fx,fy,cx,cy = map(float,lines(self.mono,"calibration")[0])
        self.K = np.array([[fx,0.,cx],[0.,fy,cy],[0.,0.,1.]])
        self.shape = self.read(0)[1].shape
        self.low_K,self.selection = sampled(self.K,self.shape)
        self.writes = list(range(0,len(self.times),8))
        self.queries = list(range(4,len(self.times),8))

    def close(self):
        self.mono.close()
        self.depth.close()

    def truth(self):
        raw = np.loadtxt(io.BytesIO(self.mono.read(self.name+"/groundtruth.txt")))
        if self.name.startswith("sfm_"):
            return sfm_references(raw, self.times)
        return references(raw,self.times)

    def read(self,i,*,held=False):
        if (i%8==4)!=held or not 0<=i<len(self.schedule):
            raise ValueError("crossing write and evaluation clocks")
        def image(file,key):
            return cv2.imdecode(np.frombuffer(file.read(self.name+"/"+key),"u1"),cv2.IMREAD_UNCHANGED)
        _,x,_,d = self.schedule[i]
        color,z = image(self.mono,x),image(self.depth,d)
        if color.shape!=(*z.shape,3) or z.dtype!=np.uint16 or color.dtype!=np.uint8:
            raise ValueError("inconsistent RGB-D")
        return color[:,:,::-1].copy(),z

    def mapping(self,ids):
        if not ids or ids!=sorted(set(ids)) or not set(ids)<=set(self.writes):
            raise ValueError("invalid admission")
        colors,depths,h = [],[],sha256()
        for i in ids:
            c,z = self.read(i)
            colors.append(c[self.selection])
            depths.append(z[self.selection])
            h.update(colors[-1].tobytes()+depths[-1].astype("<u2").tobytes())
        return np.stack(depths),np.stack(colors),h.hexdigest()


def trace(s,mode):
    if s not in FILES or mode not in VIEWS:
        raise ValueError("unknown stream")
    return ROOT/mode/"tracks"/(s+".csv")


def track(video,mode):
    file = trace(video.name,mode)
    meta, = read(ROOT/mode/"reports"/(video.name+".csv"))
    data = read(file)
    assert digest(file)==meta["track"] and video.component_sha==[meta["mono"],meta["rgbd"]]
    assert [int(r["index"]) for r in data]==video.writes
    assert [float(r["time"]) for r in data]==video.times[video.writes].tolist()
    poses = {int(r["index"]):np.array(json.loads(r["T_wc"])) for r in data if r["T_wc"]}
    assert len(poses)==int(meta["written"])
    return poses,meta


def source(video,mode):
    poses,meta = track(video,mode)
    ids = list(poses)
    depth,rgb,h = video.mapping(ids)
    assert h==meta["sensor"]
    return (depth,rgb,np.stack(list(poses.values())),video.low_K),ids,meta


def queries(video,mode):
    reference = video.truth()
    if mode=="known":
        T0 = np.linalg.inv(reference[next(i for i in video.writes if i in reference)])
    else:
        poses,_ = track(video,mode)
        j = next(i for i in poses if i in reference)
        T0 = poses[j]@np.linalg.inv(reference[j])
    for i in video.queries:
        if i not in reference:
            yield i,None
        else:
            c,z = video.read(i,held=True)
            yield i,(T0@reference[i],c,z)
