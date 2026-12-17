"""Post-run evidence on camera provenance and the isolated raw inputs."""
from argparse import ArgumentParser
from pathlib import Path
from hashlib import sha256
import json

import cv2
import numpy as np
from experiments.v3b_report import read,save
from experiments.v3d_rectify import dense_right
from experiments.v3c_duel import file_hash
from splatgain.v3.tum import pairs


def audit(work,tum,scene):
    root=tum/('rgbd_dataset_freiburg'+scene)
    packets,_=pairs(root)
    source=work/'sensors'/scene
    expected=(work/'log'/(scene+'.sha')).read_text().strip()
    folders=[work/'formal'/scene/k for k in ('sg','stereo')]
    go=folders[1]
    rows=read(work/'eval'/scene/'tracking.csv')
    meta=[json.loads((p/'done.json').read_text()) for p in folders]
    if len(rows)!=2 or not all(x['manifest']==file_hash(source/'sensor.jsonl') for x in meta):
        raise ValueError('seal mismatch')
    if (go/'mav0/gt_trajectory.csv').exists() or (go/'gt_trajectory.csv').exists():
        raise ValueError('no supplied trajectory permitted')
    runlog=(go/'run.log').read_text(errors='replace')
    if 'GT pose mapping:' in runlog or 'adapter stereo baseline 0.075' not in runlog:
        raise ValueError('invalid tracking configuration')
    digest=sha256()
    digest_right=sha256()
    indices=[]
    keyframes=0
    if {x.name for x in source.iterdir()}!={'sensor.jsonl','rgb','depth'}:
        raise ValueError('extra inputs')
    # isolate() hashes each canonical JSON payload before appending the newline.
    for text in (source/'sensor.jsonl').read_text().splitlines():
        r=json.loads(text)
        i=int(r['id'])
        indices.append(i)
        frame=json.loads(packets[i][2])
        for k in ('rgb','depth'):
            path=source/r[k]
            if path.resolve(strict=True)!=(root/frame[k]).resolve(strict=True):
                raise ValueError('mismatched image')
            digest.update(path.read_bytes())
        digest.update(text.encode())
        name=f'{i:05}.png'
        def same(stream,k):
            if (go/'mav0'/stream/'data'/name).resolve(strict=True)!=(source/r[k]).resolve(strict=True):
                raise ValueError('wrong stream data')
        same('cam0','rgb')
        if i%8==0:
            same('rgb0','rgb')
            same('depth0','depth')
            keyframes+=1
        actual=cv2.imread(str(go/'mav0/cam1/data'/name),0)
        test=dense_right(cv2.imread(str(source/r['rgb']),0),cv2.imread(str(source/r['depth']),-1))
        if not np.array_equal(test,actual):
            raise ValueError('cannot regenerate the right view from just this frame')
        digest_right.update(actual.tobytes())
    if indices!=[i for i in range(len(packets)) if i%40!=39] or expected!=digest.hexdigest():
        raise ValueError('different frame set')
    for arm,path,r in zip(('sg','stereo'),folders,rows):
        trace=path/('issued.csv' if arm=='sg' else 'okvis2-slam_trajectory.csv')
        final=path/('corrected.csv' if arm=='sg' else 'okvis2-slam-final-ba-gs_trajectory.csv')
        yield dict(scene=scene,arm=arm,input_sha=expected,manifest=r['manifest'],
                   regenerated_right=len(indices) if arm=='stereo' else 0,
                   right_sha=digest_right.hexdigest() if arm=='stereo' else '',
                   offered=len(indices),map_slots=keyframes,integrated=r['integrated'],
                   issued_sha=file_hash(trace),final_sha=file_hash(final),map_sha=r['sha'],
                   okvis_sha=file_hash(go/'config/okvis2.yaml') if arm=='stereo' else '',
                   se_sha=file_hash(go/'config/se2.yaml') if arm=='stereo' else '',
                   optim_sha=file_hash(go/'config/optimization_params_tum_rgbd_gs.json') if arm=='stereo' else '')


if __name__=='__main__':
    p=ArgumentParser(description=__doc__)
    p.add_argument('scene')
    p.add_argument('--work',type=Path,default=Path('work'))
    p.add_argument('--tum',type=Path,default=Path('../data/tum'))
    a=p.parse_args()
    cv2.setNumThreads(1)
    rows=list(audit(a.work,a.tum,a.scene))
    save(a.work/'eval'/a.scene/'contract.csv',rows)
    print(a.scene,rows[1]['regenerated_right'],rows[1]['input_sha'][:12])
