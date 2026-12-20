"""Identical frozen-query readout of post-seal maps, including unobserved pixels."""
import os,time,json,sys
from pathlib import Path
from hashlib import sha256
from functools import lru_cache
import cv2
import torch
import numpy as np
from scipy.spatial.transform import Rotation
from experiments.v3_map_seed import queries
from experiments.v3h_render import scene as gofield,digest
from experiments.v3h_stream_report import read,publish
from experiments.v3l_stream import LABELS,SCENES
from experiments.v3e_paired import compare
from experiments.v3j_score import summary
from splatgain.v3.tum import pairs
from splatgain.v3.metrics import ssim
from splatgain.seedmap import SeedMap


def tensor(x):
    return torch.as_tensor(np.ascontiguousarray(x),device='cuda',dtype=torch.float32)


def field(src,go):
    if go:
        p,=list((src/'goRun/gs/merged').glob('*/point_cloud.ply'))
        info,=read(src/'verified.csv')
        if digest(p)!=info['sha']:raise ValueError('PLY mismatch')
        return gofield(p),info['sha'],info['track'],int(info['writes'])
    info,=read(src/'sealed.csv')
    model=SeedMap.load(src/'map.npz')
    if info['output_sha']!=model.fingerprint:raise ValueError('changed map')
    g=model.field
    q=Rotation.from_matrix(g.orientation.numpy()).as_quat()[:,[3,0,1,2]]
    return (g.center.cuda(),tensor(q),g.log_scale.cuda().exp(),g.opacity_logit.cuda().sigmoid(),
            g.rgb.cuda(),None),info['output_sha'],info['track_sha'],int(info['writes'])


def render(f,q):
    import gsplat
    p,r,s,o,c,sh=f
    V=tensor(np.linalg.inv(q.pose))[None]
    K=tensor(q.K)[None]
    K[:,:2,2]+=.5
    img,a,_=gsplat.rasterization(p,r,s,o,c,V,K,640,480,packed=False,eps2d=.09,near_plane=.05,
              render_mode='RGB+ED',sh_degree=sh,backgrounds=K.new_full((1,3),.05))
    rgb=(img[0,:,:,:3]*255).clamp(0,255).byte().cpu().numpy()
    z=torch.where(a[0,:,:,0]>=.5,img[0,:,:,3],0.).cpu().numpy()
    if not np.isfinite(z).all() or z.min()<0:raise ValueError('bad raster')
    return rgb,z


@lru_cache(maxsize=2)
def query_list(s):
    p=Path('data')/('rgbd_dataset_freiburg'+s)
    from splatgain.v3.tum import poses,role,verify_track
    from experiments.v3_map_seed import observation
    seq=pairs(p)[0]
    refs=poses(p,[v[0] for v in seq])
    track=verify_track(seq,read(Path('tracks')/(s+'.csv')))
    anchor=next(i for i in range(0,len(seq),8) if i in track and seq[i][0] in refs)
    if anchor==0:
        if not np.allclose(track[0],np.eye(4)):raise ValueError('unexpected origin')
        return list(queries(p,seq))
    # Where the first sensor lacks mocap, use the first *sensor* common to both.
    origin=refs[seq[anchor][0]]
    print('reference anchor',s,anchor,flush=True)
    return [(i,observation(p,v,track[anchor]@np.linalg.solve(origin,refs[v[0]]) if v[0] in refs else None))
            for i,v in enumerate(seq) if role(i,40)=='query']


def measured(q):
    z=q.depth.astype('d')
    valid=(z>=.30)&(z<=8.)
    edge=np.zeros_like(valid)
    for a,b in [(np.s_[1:,:],np.s_[:-1,:]),(np.s_[:,1:],np.s_[:,:-1])]:
        d=valid[a]&valid[b]&(np.abs(z[a]-z[b])>.10)
        edge[a]|=d
        edge[b]|=d
    return valid,z[valid],edge[valid]


@torch.inference_mode()
def evaluate(s,arm,k,src,out,model,*,save_views=None):
    import gsplat
    f,sha,track,writes=field(src,arm=='go')
    control,=read(Path('external')/s/'verified.csv')
    if track!=control['track'] or writes!=int(control['writes']):raise ValueError('clock mismatch')
    order=query_list(s)
    checks=sha256()
    rows=[]
    samples=[]
    for i,q in order:
        checks.update(np.int64(i).tobytes())
        if q.pose is None:
            checks.update(b'no-reference')
            continue
        checks.update(q.pose.tobytes()+q.K.tobytes()+q.depth.tobytes()+q.rgb.tobytes())
        rgb,z=render(f,q)
        truth=np.rint(q.rgb*255).astype('u1')
        part,_=compare(measured(q),z,z)
        rows.append(dict(index=i,**part['sg'],sse=int(np.square(truth.astype('i4')-rgb).sum(dtype='i8')),
                         channels=rgb.size,ssim=ssim(truth.astype('f')/255.,rgb.astype('f')/255.)))
        samples.append((truth,rgb))
        if len(samples)==6 or i==order[-1][0]:
            fill(model,samples,rows)
        if save_views if save_views is not None else k in (0,11) and arm in ('go','direct','trace','pool','split'):
            np.savez(out/f'{i}.npz',z=z,rgb=rgb)
    if samples:fill(model,samples,rows)
    if len(rows)==0:raise ValueError('no usable reference pose')
    values=dict(scene=s,arm=arm,seed=k,planned=len(order),missing=len(order)-len(rows),points=len(f[0]),
                writes=writes,map_sha=sha,queries=checks.hexdigest(),track=track,gsplat=gsplat.__version__,**summary(rows))
    publish(out,'per_view',rows)
    publish(out,'summary',[values])
    print(s,arm,k,len(order),len(rows),values['mae_cm'],values['ok10_pct'],values['psnr'],flush=True)


def fill(model,samples,rows):
    def batch(v):
        return tensor(np.stack(v)).permute(0,3,1,2).contiguous()/127.5-1
    a,b=zip(*samples,strict=True)
    values=model(batch(a),batch(b)).flatten().cpu().tolist()
    for row,val in zip(rows[-len(samples):],values,strict=True):
        if not np.isfinite(val):raise ValueError('bad perceptual score')
        row['lpips']=val
    samples.clear()


def worker(slot,count,exchange=False):
    from experiments.v3l_stream import EXCHANGES,SEEDS
    import lpips
    torch.set_num_threads(1)
    cv2.setNumThreads(1)
    torch.backends.cudnn.enabled=False
    model=lpips.LPIPS(net='squeeze',version='0.1',verbose=False).cuda().eval()
    arms=[(a,k) for k in SEEDS for a in EXCHANGES] if exchange else [('go',0),*LABELS]
    prefix='sgl_swap' if exchange else 'sgl_persist'
    todo=[(s,a,k) for a,k in arms for s in SCENES][slot::count]
    while todo:
        pending=[]
        for s,a,k in todo:
            path=Path('external')/s if a=='go' else Path('maps')/s/f'{a}_{k}'
            out=Path('scores')/s/f'{a}_{k}'
            if (out/'summary.csv').exists():continue
            if a!='go' and not (path/'done.json').exists():
                pending.append((s,a,k))
                continue
            out.mkdir(exist_ok=True,parents=True)
            evaluate(s,a,k,path,out,model)
        if pending:
            if len(list((Path(os.environ['BASE'])/'log').glob(prefix+'_*.exit')))==13 and len(pending)==len(todo):
                if any(not (Path('maps')/s/f'{a}_{k}/done.json').exists() for s,a,k in pending):
                    raise ValueError('unfinished mapper')
            time.sleep(4)
        todo=pending


if __name__=='__main__':worker(int(sys.argv[1]),int(sys.argv[2]),'--exchange' in sys.argv[3:])
