"""Read one camera from a v8_stream field and a camera CSV alone, without a checkpoint or raw views."""
import argparse
import csv
from pathlib import Path
import struct

import numpy as np
from scipy.spatial.transform import Rotation
from .v5_wire import decode


def load(path):
    buf = Path(path).read_bytes()
    if len(buf) < 188:
        raise ValueError("truncated two-layer field")
    cut = struct.unpack_from("<I",buf,0)[0]+4
    return decode(buf[4:cut]),decode(buf[cut:])


def camera(path, index):
    with Path(path).open(encoding="utf-8",newline="") as file:
        poses = list(csv.DictReader(file))
    if not 0<=index<len(poses):
        raise ValueError("camera index outside supplied trajectory")
    p = poses[index]
    t = np.eye(4)
    t[:3,3] = [float(p["p"+k])for k in "xyz"]
    q = np.array([float(p["q"+k])for k in "xyzw"])
    if not np.isfinite(t).all() or not np.isfinite(q).all() or abs(np.linalg.norm(q)-1.)>1.e-5:
        raise ValueError("invalid pose")
    t[:3,:3] = Rotation.from_quat(q).as_matrix()
    return np.linalg.inv(t).astype("f")


def load_complete(path):
    """Return the old two-layer representation or the directional extension, without a model."""
    with Path(path).open("rb") as stream:
        head=stream.read(8)
    if head==b"SG8DIR01":
        from .v8_radiance import unpack
        return unpack(Path(path).read_bytes())
    return load(path),None


def load_frame(path):
    """Read any supported representation, including a checked table without depth."""
    with Path(path).open("rb") as stream:
        magic=stream.read(8)
    if magic==b"SG8RAY01":
        from .v8_context import split
        from .v8_radiance import unpack
        field,ambient=split(Path(path).read_bytes(),"cpu")
        pair,codes=unpack(field)
        return pair,codes,ambient
    pair,codes=load_complete(path)
    return pair,codes,None


def draw(pair, pose, coeff=None, ambient=None):
    import torch
    from .v7_observe import render
    from .v7_service import initialize
    initialize()
    with torch.inference_mode():
        K = torch.tensor([[525.,0.,320.],[0.,525.,240.],[0.,0.,1.]],device="cuda")
        view = torch.from_numpy(pose[None]).cuda()
        def one(field,layer):
            g=torch.from_numpy(field).cuda()
            if coeff is not None and coeff[layer].shape[-1]:
                from .v8_radiance import appearance
                codes=torch.from_numpy(coeff[layer].copy()).cuda()
                centre=torch.linalg.inv(view)[:,:3,3]
                g[:,11:14]=appearance(g,codes,centre)[0]
            pic,a,_=render(g,view,K,480,640)
            z = torch.where(a[0,:,:,0]>=.5,pic[0,:,:,3],0.)
            return pic[0,:,:,:3],z,a[0]
        c0,z0,a0=one(pair[0],0)
        c1,z1,a1=one(pair[1],1)
        keep = z1>0
        z = torch.where(keep,z1,z0)
        color = torch.where(keep[:,:,None],torch.lerp(c0,(c1-.05*(1.-a1))/a1.clamp_min(.5),.35),c0)
        if ambient is not None:
            from .v8_unranged import angular,apply
            ids=angular(K,torch.linalg.inv(view)[:,:3,:3],480,640)[0]
            transmission=(1.-a0[...,0]).clamp(0.,1.)*torch.where(keep,.65,1.)
            color=apply(color,transmission,ids,ambient.to(view))
        return (255*color).clamp(0,255).byte().cpu().numpy(),z.cpu().numpy()


def main():
    from PIL import Image
    parser=argparse.ArgumentParser()
    parser.add_argument("--field",required=True,type=Path)
    parser.add_argument("--cameras",required=True,type=Path)
    parser.add_argument("--index",type=int,default=0)
    parser.add_argument("--out",required=True,type=Path)
    args=parser.parse_args()
    pair,coeff,ambient=load_frame(args.field)
    rgb,z=draw(pair,camera(args.cameras,args.index),coeff,ambient)
    assert rgb.shape==(480,640,3) and np.isfinite(z).all() and (z>=0).all()
    args.out.mkdir(parents=True,exist_ok=False)
    Image.fromarray(rgb).save(args.out/"rgb.png")
    np.save(args.out/"depth_m.npy",z,allow_pickle=False)
    print(len(pair[0]),len(pair[1]),int((z>0).sum()))


if __name__=="__main__":
    main()
