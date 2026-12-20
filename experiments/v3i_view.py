"""Render v3i directly from two frozen Gaussian files and a camera. No RGB-D frames.

Example: python -m experiments.v3i_view field.npz background.npz K.npy view.npz
An optional 4x4 camera-to-world matrix can be supplied with --camera. The
output stores RGB8, measured-surface depth in metres and the requested T_wc.
"""
from argparse import ArgumentParser
from pathlib import Path
import numpy as np

from experiments.v3h_render import scene
from experiments.v3i_render import combine,rank_blocks,check_index


class CameraMap:
    def __init__(self,field,background,K,*,groups=1276):
        import torch
        self.K=torch.as_tensor(K,dtype=torch.float32,device='cuda').clone()[None]
        self.K[:,:2,2]+=.5
        self.p=scene(field)[:5]
        self.b=scene(background)[:5]
        with np.load(field) as z,np.load(background) as bg:
            self.poses=z['anchors']
            self.offsets=z['offsets']
            self.sky=bg['offsets']
            if not np.array_equal(self.poses,bg['anchors']) or self.sky[-1]!=len(self.b[0]):
                raise ValueError('different anchor order or count')
        check_index(len(self.p[0]),self.offsets,self.poses,groups)

    def __call__(self,T):
        import torch
        import gsplat
        if (T.shape!=(4,4) or not np.isfinite(T).all() or not np.allclose(T[3],[0,0,0,1])
                or not np.allclose(T[:3,:3].T@T[:3,:3],np.eye(3),atol=1e-6)
                or np.linalg.det(T[:3,:3])<=0):
            raise ValueError('a rigid camera-to-world estimate is required')
        V=torch.as_tensor(np.linalg.inv(T),device='cuda',dtype=torch.float32)[None]
        def render(values,geometry=True):
            options=dict(render_mode='RGB')
            if geometry:
                options.update(render_mode='RGB+ED',backgrounds=self.K.new_full((1,3),.05))
            color,alpha,_=gsplat.rasterization(*values,V,self.K,640,480,packed=False,
                                                eps2d=.09,near_plane=.05,**options)
            return color,alpha
        with torch.inference_mode():
            mixed=render(self.p)
            groups=list(rank_blocks(self.poses,T,self.offsets))
            for band in reversed(groups):
                subset=[torch.cat([x[a:b] for _,a,b in band]) for x in self.p]
                band_result=render(subset)
                mixed=combine(*mixed,*band_result)
            image,alpha=mixed
            z=torch.where(alpha[0,:,:,0]>=.5,image[0,:,:,3],0.)
            rgb=(image[0,:,:,:3]*255).clamp(0,255).byte()
            i,a,b=groups[0][0]
            l,h=self.sky[i:i+2]
            if h>l:
                fg,af=render([x[a:b] for x in self.p],False)
                bg,ab=render([x[l:h] for x in self.b],False)
                c=rgb.float()/255.
                combined=c+ab[0]*(fg[0]-c)+(1.-af[0])*bg[0]
                rgb=(combined.clamp(0.,1.)*255.).round().byte()
            return rgb.cpu().numpy(),z.cpu().numpy()


if __name__=='__main__':
    p=ArgumentParser(description=__doc__)
    for key in ('field','background','intrinsics','out'):
        p.add_argument(key,type=Path)
    p.add_argument('--camera',type=Path)
    p.add_argument('--anchor',type=int,default=0)
    a=p.parse_args()
    renderer=CameraMap(a.field,a.background,np.load(a.intrinsics))
    T=np.load(a.camera) if a.camera else renderer.poses[a.anchor]
    rgb,depth=renderer(T)
    with a.out.open('xb') as f:
        np.savez(f,rgb=rgb,depth_m=depth,T_wc=T)
