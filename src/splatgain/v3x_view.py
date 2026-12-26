"""Render an SG16 file at a specified world pose, with no RGB-D or model dependencies."""
import argparse
from hashlib import sha256
from pathlib import Path
import json
import numpy as np
from .v3x_compact import unpack


def camera(T,K,width,height):
    T,K = np.asarray(T,dtype=float),np.asarray(K,dtype=float)
    if T.shape!=(4,4) or not np.isfinite(T).all() or not np.allclose(T[3],[0.,0.,0.,1.],atol=1.e-7,rtol=0.):
        raise ValueError("a finite camera-to-world matrix is required")
    R = T[:3,:3]
    if not np.allclose(R.T@R,np.eye(3),atol=1.e-5,rtol=0.) or np.linalg.det(R)<=0.:
        raise ValueError("camera rotation must be a proper rotation")
    if (K.shape!=(3,3) or not np.isfinite(K).all() or min(K[0,0],K[1,1])<=0.
        or not np.allclose(K[2],[0.,0.,1.]) or K[0,1]!=0 or K[1,0]!=0):
        raise ValueError("a calibrated pinhole camera is required")
    if any(not isinstance(d,int) or d<1 for d in (width,height)):
        raise ValueError("invalid image size")
    K = K.copy()
    K[:2,2] += .5
    return np.linalg.inv(T),K


def render(g,T,K,*,width=640,height=480):
    """Return RGB8, depth in metres (zero on misses), and unthresholded opacity."""
    import torch
    import gsplat
    V,intrinsic = camera(T,K,width,height)
    tensor = lambda v: torch.as_tensor(np.ascontiguousarray(v),device="cuda",dtype=torch.float32)
    with torch.inference_mode():
        p = tensor(g)
        features = tuple(x.contiguous() for x in (p[:,:3],p[:,3:7],p[:,7:10],p[:,10],p[:,11:]))
        image,alpha,_ = gsplat.rasterization(*features,tensor(V)[None],tensor(intrinsic)[None],width,height,
                      near_plane=.05,eps2d=.09,packed=False,render_mode="RGB+ED",backgrounds=p.new_full((1,3),.05))
        a = alpha[0,:,:,0]
        z = torch.where(a>=.5,image[0,:,:,3],0.)
        if not (image.isfinite().all() and a.isfinite().all() and (z>=0.).all()):
            raise FloatingPointError("invalid rendered field")
        return (image[0,:,:,:3]*255.).clamp(0,255).byte().cpu().numpy(),z.cpu().numpy(),a.cpu().numpy()


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("field",type=Path)
    ap.add_argument("output",type=Path,help="new .npz with rgb, depth_m, alpha, T_wc and K")
    ap.add_argument("--camera",type=Path,required=True,help="4x4 T_wc NumPy matrix")
    ap.add_argument("--intrinsics",type=Path,required=True,help="3x3 unshifted OpenCV matrix")
    ap.add_argument("--width",type=int,default=640)
    ap.add_argument("--height",type=int,default=480)
    args = ap.parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)
    T,K = (np.load(p,allow_pickle=False) for p in (args.camera,args.intrinsics))
    blob = args.field.read_bytes()
    g = unpack(blob)
    rgb,z,a = render(g,T,K,width=args.width,height=args.height)
    with args.output.open("xb") as stream:
        np.savez_compressed(stream,rgb=rgb,depth_m=z,alpha=a,T_wc=T,K=K)
    print(json.dumps(dict(sha256=sha256(blob).hexdigest(),points=len(g),width=args.width,
                          height=args.height,hit=int(np.count_nonzero(z)))))


if __name__=="__main__":
    main()
