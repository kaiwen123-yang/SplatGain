"""Post-seal common gsplat RGB and expected-Z rendering, same convention as v3f."""
import argparse
from hashlib import sha256
import json
from pathlib import Path

import cv2
import numpy as np
from experiments.v3e_measure import FRAMES, read


def cameras(graph, old, output):
    from experiments.v3f_paths import query_cameras
    from experiments.v3h_rebuild import read_poses
    ns=np.load(old/'eval_ns.npy')
    a=np.load(old/'sg_views.npy')
    with np.load(graph.parent.parent/'graph/recent_none.npz') as z:
        original=dict(zip(z['ids'],z['poses']))
    def queries(p):
        out=np.full((10204,4,4),np.nan)
        for i,T in query_cameras(p,ns).items():
            out[i]=T
        return out
    if not np.allclose(queries(original),a,rtol=0,atol=1e-7,equal_nan=True):
        raise ValueError('v3f camera interpolation not reproduced')
    new=queries(read_poses(graph,list(original)))
    if (not np.array_equal(np.isfinite(a),np.isfinite(new)) or
            np.isfinite(new[:,0,0]).sum()!=1270):
        raise ValueError('camera support changed')
    np.save(output,new)


def numbers(path):
    with path.open('rb') as f:
        fields=[]
        n=None
        for _ in range(160):
            line=f.readline().decode().strip()
            if line.startswith('element vertex '):
                n=int(line.split()[-1])
            if line.startswith('property '):
                if not line.startswith('property float '):
                    raise ValueError('not a floating point PLY')
                fields.append(line.split()[-1])
            if line=='end_header':
                break
        else:
            raise ValueError('no PLY header')
        if not n or path.stat().st_size!=f.tell()+4*n*len(fields):
            raise ValueError('incomplete PLY')
        if (fields[:3]!=['x','y','z'] or fields[-8:]!=['opacity','scale_0','scale_1','scale_2',
                                                        'rot_0','rot_1','rot_2','rot_3']):
            raise ValueError('unknown PLY fields')
        return np.memmap(path,dtype='<f4',mode='r',offset=f.tell(),shape=(n,len(fields)))


def scene(path):
    import torch
    def cuda(a):
        return torch.as_tensor(np.ascontiguousarray(a),device='cuda',dtype=torch.float32)
    if path.suffix=='.ply':
        raw=numbers(path)
        if raw.shape[1]!=62:
            raise ValueError('expected GOFusion SH3 model')
        p,q,s,o=map(cuda,(raw[:,:3],raw[:,58:62],raw[:,55:58],raw[:,54]))
        rgb=cuda(np.concatenate((raw[:,None,6:9],raw[:,9:54].reshape(-1,3,15).transpose(0,2,1)),axis=1))
        sh=3
    else:
        with np.load(path,allow_pickle=False) as z:
            p,q,s,o,rgb=[cuda(z[k]) for k in ('center','quat','log_scale','opacity_logit','rgb')]
        sh=None
    return p,q,s.exp(),o.sigmoid(),rgb,sh


def digest(path):
    h=sha256()
    with path.open('rb') as f:
        while b:=f.read(2**20):
            h.update(b)
    return h.hexdigest()


def run(path,views,Kfile,out,*,frames=FRAMES):
    import torch
    import gsplat
    import lz4.frame as lz
    torch.set_num_threads(1)
    cv2.setNumThreads(1)
    meta=dict(model=digest(path),views=digest(views),K=digest(Kfile),gsplat=gsplat.__version__)
    out.mkdir(parents=True,exist_ok=True)
    receipt=out/'input.json'
    if receipt.exists() and json.loads(receipt.read_text())!=meta:
        raise ValueError('changed inputs')
    receipt.write_text(json.dumps(meta))
    X=np.load(views)
    K=torch.as_tensor(np.load(Kfile),device='cuda',dtype=torch.float32)[None]
    K[:,:2,2]+=.5
    p,q,s,o,rgb,sh=scene(path)
    blank=0
    for n,i in enumerate(frames):
        dst=out/str(i)
        valid=np.isfinite(X[i]).all()
        blank+=int(not valid)
        if dst.exists():
            continue
        if valid:
            V=torch.as_tensor(np.linalg.inv(X[i]),device='cuda',dtype=torch.float32)[None]
            image,alpha,_=gsplat.rasterization(p,q,s,o,rgb,V,K,640,480,packed=False,
                eps2d=.09,near_plane=.05,render_mode='RGB+ED',sh_degree=sh,
                backgrounds=K.new_full((1,3),.05))
            c=(image[0,:,:,:3]*255).clamp(0,255).byte().cpu().numpy()
            z=image[0,:,:,3].cpu().numpy()
            a=alpha[0,:,:,0].cpu().numpy()
            if not np.isfinite(z).all() or not np.isfinite(a).all() or z.min()<0:
                raise ValueError('invalid rendering')
            depth=np.where(a>=.5,z,0.).astype('<f4')
        else:
            c=np.zeros((480,640,3),'u1')
            depth=np.zeros((480,640),'<f4')
        tmp=dst.with_suffix('.tmp')
        tmp.write_bytes(lz.compress(c.tobytes()+depth.tobytes()))
        tmp.replace(dst)
        if n%100==0:
            print('render',n,flush=True)
    meta.update(queries=len(frames),missing=blank,points=len(p))
    (out/'rendered.json').write_text(json.dumps(meta,indent=2))
    print(meta)


def decode(root,k):
    import lz4.frame as lz
    b=lz.decompress((root/str(k)).read_bytes())
    return (np.frombuffer(b,'u1',count=480*640*3).reshape(480,640,3),
            np.frombuffer(b,'<f4',offset=480*640*3).reshape(480,640))


def percept(out,ref,*,frames=FRAMES):
    import lpips
    import torch
    torch.set_num_threads(1)
    torch.backends.cudnn.enabled=False
    model=lpips.LPIPS(net='squeeze',version='0.1',verbose=False).eval().cuda()
    def tensor(x):
        return torch.from_numpy(np.stack(x)).cuda().permute(0,3,1,2).contiguous().float()/127.5-1
    scores=[]
    with torch.inference_mode():
        for j in range(0,len(frames),8):
            group=frames[j:j+8]
            a=tensor([decode(out,k)[0] for k in group])
            b=tensor([read(ref/str(k),(480,640,3),'u1') for k in group])
            scores.extend(model(a,b).flatten().cpu().tolist())
    if len(scores)!=len(frames) or not np.isfinite(scores).all():
        raise ValueError('incomplete perception')
    (out/'lpips.json').write_text(json.dumps(scores))
    print('LPIPS',len(scores),np.mean(scores))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('action',choices=('cameras','render','percept'))
    p.add_argument('files',type=Path,nargs='+')
    a=p.parse_args()
    dict(cameras=cameras,render=run,percept=percept)[a.action](*a.files)
