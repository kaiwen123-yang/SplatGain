"""Prepare isolated input manifests for independent-camera GOFusion replays."""
from argparse import ArgumentParser
from pathlib import Path
import csv
from hashlib import sha256
import json
import os
from scipy.spatial.transform import Rotation
from experiments.v3j_protocol import verify,poses,keep


def pack(root,encoded,out):
    blobs=out/'blobs'
    for kind in ('rgb0','depth0'):
        (blobs/kind).mkdir(parents=True,exist_ok=True)
    checks={}
    for n in (1,2,3):
        src=root/str(n)
        info,rows=verify(src)
        cams=poses(src/'track.npz',keep(n))
        dst=out/str(n)
        mav=dst/'mav0'
        mav.mkdir(exist_ok=True,parents=True)
        (dst/'sealed.json').write_text(json.dumps(info))
        with (mav/'gt_trajectory.csv').open('w',newline='') as f:
            writer=csv.writer(f,lineterminator='\n')
            writer.writerow('timestamp px py pz qx qy qz qw'.split())
            writer.writerows([r['t'],*T[:3,3],*Rotation.from_matrix(T[:3,:3]).as_quat()]
                             for r,T in zip(rows,cams,strict=True))
        for kind in ('rgb0','depth0','cam0','cam1'):
            folder=mav/kind
            folder.mkdir(exist_ok=True)
            with (folder/'data.csv').open('w',newline='') as f:
                writer=csv.writer(f,lineterminator='\n')
                writer.writerow(['#timestamp [ns]','filename'])
                for r in rows:
                    name=f"m{int(r['id']):05}.png"
                    writer.writerow([r['t'],name])
                    if not kind.startswith('cam'):
                        path=blobs/kind/name
                        if not path.is_file():
                            # Export already verified lossless against raw RGB-D at original timestamps.
                            source=encoded/('1' if int(r['id'])>=3488 else '2')/'mav0'/kind/'data'/name
                            os.link(source,path)
                        checks[str(path.relative_to(out))]=sha256(path.read_bytes()).hexdigest()
    if len(checks)!=6948:
        raise ValueError('unexpected number of files')
    for path in out.glob('[123]/*/*.csv'):
        checks[str(path.relative_to(out))]=sha256(path.read_bytes()).hexdigest()
    for path in out.glob('[123]/*/*/*.csv'):
        checks[str(path.relative_to(out))]=sha256(path.read_bytes()).hexdigest()
    with (out/'hashes.txt').open('w') as f:
        for k,v in sorted(checks.items()):
            f.write(f'{v}  {k}\n')


if __name__=='__main__':
    p=ArgumentParser(description=__doc__)
    for k in ('root','encoded','out'):
        p.add_argument(k,type=Path)
    pack(**vars(p.parse_args()))
