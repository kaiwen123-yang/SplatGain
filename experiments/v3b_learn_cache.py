"""Seal additional +2/+4 keyframe supervision on the original, sensor-only prefixes."""
from argparse import ArgumentParser
from collections import deque
import hashlib
from pathlib import Path

import torch

from experiments.s8_joint import setup
from experiments.s9_report import save
from experiments.v3_learn_train import checked, atomic, files
from splatgain.seedmap import SeedMap
from splatgain.v3_learn_data import (TRAIN, packed, prefix_hash, select, sensor_stream,
                                     subset, visibility)


def run(a):
    track = a.track_root/f'{a.scene}_40'/'track.csv'
    sha = prefix_hash(track)
    chosen = {int(path.stem):path for path in files(a,a.scene)}
    out = a.output/a.scene
    out.mkdir(parents=True,exist_ok=True)
    model = SeedMap(max_additions=3072)
    stream = iter(sensor_stream(a.root,a.scene,track,train=True))
    queue = deque()
    prior = None
    rows = []
    while True:
        while len(queue)<5:
            try:
                i,v = next(stream)
            except StopIteration:
                break
            if v is not None:
                queue.append((i,v))
        if not queue:
            break
        index,current = queue.popleft()
        model.update(current)
        if index in chosen:
            src = chosen[index]
            path = out/src.name
            packet = checked(src)
            if packet['source']!=sha or packet['indices']!=[prior,index,queue[0][0]]:
                raise ValueError('source mismatch')
            full = packet['sensor']
            p = packed(model.field)
            if not torch.equal(p[full['ids']],full['p']):
                raise ValueError(f'baseline changed at {index}')
            # Equal, nonadaptive sampling. Selection never depends on a later view.
            active = select(len(full['ids']),a.tokens,.5)
            x = subset(full,active)
            ids = x['ids'].numpy()
            stamps = [queue[h-1][0] for h in (1,2,4) if len(queue)>=h]
            if path.is_file():
                item = torch.load(path,map_location='cpu',weights_only=True)
                if (item['source']!=sha or item['stamps']!=stamps or
                        not torch.equal(x['ids'],item['sensor']['ids'])):
                    raise ValueError('stale supervision, select a fresh directory')
            else:
                # The held views below are used for losses only, not in the sensor map.
                future = [subset(packet['supervision'],active)]
                for h in (2,4):
                    if len(queue)>=h:
                        future.append(visibility(p,ids,queue[h-1][1]))
                teacher = {}
                for label in ('both','cur'):
                    original = a.cache/f'adam8_{label}'/a.scene/src.name
                    data = torch.load(original,map_location='cpu',weights_only=True)
                    if data['source']!=sha or data['indices']!=packet['indices']:
                        raise ValueError('different teacher')
                    teacher[label] = data['adam']['x'][active]
                # Missing future witnesses count as unknown, never as harming the map.
                while len(future)<3:
                    view = dict(future[0])
                    view['inside'] = torch.zeros_like(view['inside'])
                    future.append(view)
                item = dict(sensor=x,source=sha,scene=a.scene,index=index,prior=prior,
                            stamps=stamps,future=future,teacher=teacher)
                atomic(item,path)
            rows.append(dict(scene=a.scene,index=index,prior=prior,one=stamps[0],
                             two=stamps[1] if len(stamps)>1 else '',
                             four=stamps[2] if len(stamps)>2 else '',
                             track_sha=sha,ids_sha=hashlib.sha256(ids.tobytes()).hexdigest(),
                             sites=len(ids),births=int(x['meta'][:,0].sum()),
                             **{f'valid{k}':int((v['inside'].bool()&(v['obs'][...,3]>.12)).sum())
                                for k,v in zip((1,2,4),item['future'],strict=True)}))
            if len(rows)%16==1:
                print(a.scene,index,len(rows),flush=True)
        prior = index
    if len(rows)!=len(chosen):
        raise ValueError('incomplete inputs')
    if not (out/'checked.csv').is_file():
        save(out/'checked.csv',rows)
    print(a.scene,len(rows),'ready',flush=True)


if __name__=='__main__':
    p = ArgumentParser(description=__doc__)
    p.add_argument('--root',type=Path,required=True)
    p.add_argument('--track-root',type=Path,required=True)
    p.add_argument('--cache',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True)
    p.add_argument('--scene',choices=TRAIN,required=True)
    p.add_argument('--samples',type=int,default=96)
    p.add_argument('--tokens',type=int,default=1024)
    setup()
    run(p.parse_args())
