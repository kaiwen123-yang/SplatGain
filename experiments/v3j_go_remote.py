"""Run and verify the existing given-camera GOFusion program in a private scrubbed workspace."""
from argparse import ArgumentParser
import csv
import hashlib
import json
import os
from pathlib import Path
import re
import resource
import subprocess
import time


def digest(path):
    with path.open('rb') as f:
        return hashlib.file_digest(f,'sha256').hexdigest()


def read(path):
    with path.open() as f:
        return list(csv.DictReader(f))


def main(fold,signature,root):
    resource.setrlimit(resource.RLIMIT_CORE,(0,0))
    root=root.resolve()
    inputs=root/'input'
    if not (inputs/'input.ok').is_file():
        raise ValueError('unsealed private inputs')
    scene=inputs/str(fold)
    data=scene/'mav0'
    info=json.loads((scene/'sealed.json').read_text())
    poses=read(data/'gt_trajectory.csv')
    expected=[int(r['timestamp']) for r in poses]
    if info['fold']!=fold or info['writes']!=len(poses) or sorted(set(expected))!=expected:
        raise ValueError('incorrect clock')
    for kind in ('rgb0','depth0','cam0','cam1'):
        listing=read(data/kind/'data.csv')
        if [int(r['#timestamp [ns]']) for r in listing]!=expected:
            raise ValueError('inconsistent timestamps')
        dst=data/kind/'data'
        dst.mkdir(exist_ok=True)
        for row in listing:
            name=row['filename']
            if not re.fullmatch(r'm\d{5}\.png',name):
                raise ValueError('unexpected name')
            p=inputs/'blobs'/('depth0' if kind=='depth0' else 'rgb0')/name
            link=dst/name
            if not link.exists():
                os.link(p,link)
            if not p.samefile(link):
                raise ValueError('changed source')
        if set(v.name for v in dst.iterdir())!={v['filename'] for v in listing}:
            raise ValueError('extra image')
    app=root/'equal/okvis2x_app_synchronous'
    if digest(app)!=signature:
        raise ValueError('unmatched binary')
    cfg=root/'config'
    work=scene/'goRun'
    work.mkdir(exist_ok=False)
    start=time.monotonic()
    command=[app,'--gt-poses','--headless',cfg/'okvis2.yaml',cfg/'se2.yaml',data,work]
    with (work/'run.log').open('xb') as f:
        proc=subprocess.run(command,cwd=work,stdout=f,stderr=subprocess.STDOUT)
    result=dict(return_code=proc.returncode,elapsed_s=time.monotonic()-start,app_sha256=signature)
    (work/'wall.json').write_text(json.dumps(result))
    if proc.returncode:
        raise RuntimeError(result)
    log=(work/'run.log').read_text(errors='replace')
    ts=[(int(t),int(u)) for t,u in re.findall('SG8 RETURN ([0-9]+) ([0-9]+)',log)]
    if (ts!=[(t,t) for t in expected] or 'GS integration failed' in log or
            '20/20' not in log or 'Processing complete.' not in log):
        raise ValueError('incomplete replay')
    row,=read(next(work.glob('*run_summary.csv')))
    model=work/f'gs/merged/iteration_{len(ts)}/point_cloud.ply'
    receipt=dict(fold=fold,writes=len(ts),keyframes=int(row['keyframes']),
        points=int(row['final_global_gaussian_count']),app=signature,sha=digest(model),
        poses=info['poses'],inputs=info['inputs'],csv=digest(data/'gt_trajectory.csv'),
        config=digest(cfg/'se2.yaml'),optimization=digest(cfg/'optimization_params_tum_rgbd_gs.json'))
    (scene/'go.json').write_text(json.dumps(receipt))
    print(receipt,flush=True)


if __name__=='__main__':
    p=ArgumentParser(description=__doc__)
    p.add_argument('fold',type=int,choices=(1,2,3))
    p.add_argument('signature')
    p.add_argument('root',type=Path)
    main(**vars(p.parse_args()))
