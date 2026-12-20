"""Write only registered training sensors at the actual model resolution to stdout."""
from pathlib import Path
import sys,json,csv
from hashlib import sha256
from PIL import Image
import numpy as np
from splatgain.v3.tum import pairs,role


def send(scene,out):
    if scene not in ('2_xyz','2_desk','3_long_office_household'):
        raise ValueError('training scenes only')
    source=Path('../data/tum')/('rgbd_dataset_freiburg'+scene)
    track=Path('work/base')/(scene+'_40')/'track.csv'
    with track.open() as f:
        index={int(r['index']):r for r in csv.DictReader(f)}
    records=[]
    for i,(t,d,line) in enumerate(pairs(source)[0]):
        if i%8 or role(i,40)!='sensor':
            continue
        rec=index[i]
        if not rec['T_wc']:continue
        if (t,d)!=(float(rec['rgb_time']),float(rec['depth_time'])):
            raise ValueError('bad training clock')
        v=json.loads(line)
        with Image.open(source/v['rgb']) as a,Image.open(source/v['depth']) as b:
            rgb=np.asarray(a.convert('RGB'))[1::4,1::4].copy()
            depth=np.asarray(b)[1::4,1::4].astype('<u2')
        records.append((i,t,json.loads(rec['T_wc']),rgb,depth))
    i,t,T,rgb,depth=map(np.asarray,zip(*records,strict=True))
    np.savez_compressed(out,scene=scene,track=sha256(track.read_bytes()).hexdigest(),ids=i,
                        times=t,poses=T,rgb=rgb,depth=depth)


if __name__=='__main__':
    send(sys.argv[1],sys.stdout.buffer)
