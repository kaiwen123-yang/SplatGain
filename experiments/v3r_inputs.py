"""Rebuild full/compact colour from retained RGB-D. Match GOFusion inputs by raw pixel bytes."""
import sys,os,cv2,json
import numpy as np
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
from pathlib import Path
from experiments.v3i_compact import choose
from experiments.v3i_radiance import build
from experiments.v3j_protocol import keep,verify,digest,LAPS
from experiments.v3h_stream_report import publish
C=Path(os.environ['COR'])
Q=Path(os.environ['VQ'])/'corridor/maps'
B=Path(os.environ['BASE'])/'go'


def color(n):
    src=C/f'paths/{n}'
    verify(src)
    d=C/f'maps/{n}/maps'
    out=C/f'limit/{n}/maps'
    K=np.load(src/'K.npy')
    build(src/'frames',src,src/'track.npz',d/'background.npz',anchors=keep(n)[1::3])
    with np.load(d/'background.npz') as f:
        z={k:f[k] for k in f.files}
    ids=z.pop('offsets')
    cams=z.pop('anchors')
    parts=[lo+choose(z['center'][lo:hi],T,K) for lo,hi,T in zip(ids[:-1],ids[1:],cams,strict=True)]
    which=np.concatenate(parts)
    z={k:x[which] for k,x in z.items()}
    z['log_scale'][:,:2]+=.5*np.log(8.)
    np.savez(out/'background.npz',**z,anchors=cams,offsets=np.r_[0,np.cumsum(list(map(len,parts)))])
    print(n,len(cams),len(which))


def check():
    metas=[verify(C/f'paths/{n}') for n in LAPS]
    images={}
    for meta,rows in metas:
        old=json.loads((Q/str(meta['fold'])/'go.json').read_text())
        assert old['inputs']==meta['inputs'] and old['poses']==meta['prior']
        assert digest(B/'equal/okvis2x_app_synchronous')==old['app']
        for key,p in [('config','se2.yaml'),('optimization','optimization_params_tum_rgbd_gs.json')]:
            assert digest(B/'config'/p)==old[key]
        for r in rows:
            assert images.setdefault(int(r['id']),r['sha'])==r['sha']
    assert len(images)==3474
    def raw(i):
        rgb,mm=[cv2.imread(str(B/f'input/blobs/{s}/m{i:05d}.png'),-1) for s in ['rgb0','depth0']]
        assert mm.dtype==np.uint16 and rgb.dtype==np.uint8
        return sha256(rgb[:,:,::-1].tobytes()+mm.tobytes()).hexdigest()==images[i]
    with ThreadPoolExecutor(4) as pool:assert all(pool.map(raw,images))
    (B/'input/input.ok').write_text(digest(B/'input/poses.sha'))
    print('verified',len(images),'unique RGB-D pairs')


def finish():
    rows=[]
    for n in LAPS:
        src=B/f'input/{n}'
        dest=C/f'maps/{n}'
        r=json.loads((src/'go.json').read_text())
        meta,_=verify(C/f'paths/{n}')
        assert all(r[k]==meta[k] for k in ('inputs','poses','writes','fold'))
        model=src/f"goRun/gs/merged/iteration_{r['writes']}/point_cloud.ply"
        assert digest(model)==r['sha']
        for old,new in [(model,dest/'GOFusion.ply'),(src/'go.json',dest/'go.json')]:
            if not new.exists():new.symlink_to(old)
            assert new.samefile(old)
        rows.append(r)
    publish(Path('results/v3r'),'gofusion',rows)


if __name__=='__main__':
    cv2.setNumThreads(1)
    arg=sys.argv[1]
    if arg=='check':check()
    elif arg=='finish':finish()
    else:color(int(arg))
