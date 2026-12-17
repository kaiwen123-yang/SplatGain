"""Check for empty RGB in GOFusion's own PNG exports before an independent reload."""
from argparse import ArgumentParser
from pathlib import Path
import json
import cv2
import numpy as np
from experiments.v3b_report import save


def audit(run):
    out=run/'output'
    folder=out/'gs/rendered_rgb'
    rec=json.loads((run/'receipt.json').read_text())
    stems=[f'm{i:05}.png' for i in range(len(rec['ids']))]
    names=sorted(path.name for path in folder.glob('*.png'))
    if names!=stems:
        raise ValueError(('missing native images',len(names),len(stems)))
    for i,name in enumerate(names):
        row=dict(index=rec['ids'][i],packet=i)
        for key,root in [('observed',run/'mav0/rgb0/data'),('native',folder)]:
            im=cv2.imread(str(root/name),cv2.IMREAD_COLOR)
            if im is None or im.shape!=(480,640,3):
                raise ValueError('invalid image')
            row[key+'_max']=int(im.max())
            row[key+'_mean']=float(im.mean())
            row[key+'_nonblack']=int(np.count_nonzero(im.max(axis=2)))
        yield row


if __name__=='__main__':
    p=ArgumentParser(description=__doc__)
    p.add_argument('--run',type=Path,required=True)
    p.add_argument('--out',type=Path,required=True)
    a=p.parse_args()
    cv2.setNumThreads(1)
    rows=list(audit(a.run))
    print(len(rows),sum(r['observed_max']==0 for r in rows),sum(r['native_max']==0 for r in rows))
    save(a.out,rows)
