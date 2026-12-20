"""Export the four registered TUM C0 runs and the necessary frames only.

Invoke on the original v3 workspace. Standard output is a tar stream for a
private working directory. References are used only by the post-seal reader.
"""
from pathlib import Path
import csv
import json
import sys
import tarfile
from splatgain.v3.tum import pairs, role


def collect(root,scene):
    data=root/'data'/'tum'/('rgbd_dataset_freiburg'+scene)
    label=scene[2:] if scene in ('1_desk','1_xyz') else scene
    track=root/'repo'/'work'/'base'/(label+'_40')/'track.csv'
    readings,_=pairs(data)
    with track.open() as f:
        ledger=[(int(r['index']),float(r['rgb_time']),float(r['depth_time'])) for r in csv.DictReader(f)]
    if ledger!=[(i,t,d) for i,(t,d,_) in enumerate(readings) if role(i,40)=='sensor']:
        raise ValueError('track timestamps changed')
    yield track,'tracks/'+scene+'.csv'
    for k in ('rgb.txt','depth.txt','groundtruth.txt'):
        yield data/k,f'data/{data.name}/{k}'
    for i,(_,_,line) in enumerate(readings):
        if i%8==0 or role(i,40)=='query':
            record=json.loads(line)
            for kind in ('rgb','depth'):
                key=record[kind]
                if not (data/key).resolve(strict=True).is_relative_to(data.resolve()):
                    raise ValueError('unexpected data path')
                yield data/key,f'data/{data.name}/{key}'


if __name__=='__main__':
    with tarfile.open(fileobj=sys.stdout.buffer,mode='w|',dereference=True) as tar:
        for scene in ('1_xyz','1_desk','1_room','1_desk2'):
            for path,name in collect(Path(sys.argv[1]),scene):
                tar.add(path,arcname=name,recursive=False)
