"""Compare optional D54 CPU checks to the issued trajectory in each timed full run."""
from pathlib import Path
from argparse import ArgumentParser
from experiments.v3d_input import records
from experiments.v3d_track import parse,measures
from experiments.v3b_report import save
from experiments.v3c_duel import file_hash
import numpy as np


def audit(scene,sensors,replay,formal):
    stream=list(records(sensors/scene))
    left=parse(replay/scene,'sg',stream)
    right=parse(formal/scene/'sg','sg',stream)
    for mode,filename in [('issued','issued.csv'),('final','corrected.csv')]:
        x,y=left[mode],right[mode]
        keys=sorted(set(x)&set(y))
        yield dict(scene=scene,mode=mode,repeat=len(x),formal=len(y),common=len(keys),
                   repeat_sha=file_hash(replay/scene/filename),
                   formal_sha=file_hash(formal/scene/'sg'/filename),
                   max_element=max(float(np.max(abs(x[i]-y[i]))) for i in keys),
                   **measures(x,y,keys))


if __name__=='__main__':
    p=ArgumentParser(description=__doc__)
    p.add_argument('--out',type=Path,required=True)
    p.add_argument('--base',type=Path,default=Path('work'))
    a=p.parse_args()
    scenes=['1_room','2_xyz','2_desk','3_long_office_household']
    rows=[row for s in scenes for row in audit(s,a.base/'sensors',a.base/'replay',a.base/'formal')]
    save(a.out,rows)
