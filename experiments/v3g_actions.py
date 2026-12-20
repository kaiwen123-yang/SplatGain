"""Paired structural ranking vs. later conditional renders on training scenes only."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import csv
from hashlib import sha256
from pathlib import Path

import numpy as np
import torch

from splatgain.v3_learn import camera_terms, camera_delta, composite, edit
from splatgain.v3b_learn import cost, support
from splatgain.v3g import shortlist

TRAIN = ('2_xyz','2_desk','3_long_office_household')


def propose(sensor, quota):
    # No reference, teacher or witness in the decision API.
    if set(sensor) != {'p','meta','ids','cur','old'}:
        raise ValueError('unexpected sensor keys')
    p, v = sensor['p'], sensor['cur']
    A,r,B,w = camera_terms(p, v)
    born = sensor['meta'][:,0].bool()
    b = torch.where(born, B[:,0], B[:,1])
    img, vis = composite(p,v)
    ray = (v['uv'][:,0]-v['lens'][2:])/v['lens'][:2]
    ray = torch.nn.functional.pad(ray,(0,1),value=1.)
    h = vis[:,0]/img[:,0,4].clamp_min(1.e-4)
    # Old point only, depth along its representative ray, footprint frozen.
    c = (~born)*h*(v['normal']*ray).sum(-1)
    nil = torch.zeros_like(c)
    plans = {}
    for name, J, C, full in [('raw',A*0,nil,False), ('camera_diag',A,nil,False),
                              ('camera_full',A,nil,True), ('joint_diag',A,c,False),
                              ('joint_full',A,c,True)]:
        take, pose, local, score, _ = shortlist(J,r,b,w,C,coupled=full,quota=quota)
        # A separate diagnostic actuates the profiled increments. Normal
        # comparisons use the identical point values for every ranking.
        delta = camera_delta(sensor, torch.as_tensor(pose,dtype=p.dtype))
        displacement = ray*torch.as_tensor(local,dtype=p.dtype)[:,None]
        delta[:,:3] += displacement @ v['T'][:3,:3].T/.006
        plans[name] = (torch.from_numpy(take), edit(p,delta),score)
    return plans


def evaluate(p, born, take, view):
    base = cost(composite(p, view)[0],view)
    dropped = cost(composite(p, view,'drop')[0],view)
    split = cost(composite(p, view,'split')[0],view)
    return torch.where(take,torch.where(born,dropped,split),base)


@torch.no_grad()
def scene_part(task):
    cache, rows = task
    torch.set_num_threads(1)
    stats = []
    for row in rows:
        scene, i = row['scene'], int(row['index'])
        if scene not in TRAIN or i%8:
            raise ValueError('not training keyframe')
        data = torch.load(cache/scene/f'{i:06}.pt',weights_only=True,map_location='cpu')
        sensor = data['sensor']
        digest = sha256(sensor['ids'].numpy().tobytes()).hexdigest()
        stamps = [int(row[k]) for k in ('one','two','four') if row[k]]
        if ((scene,i,row['track_sha'],row['ids_sha'],stamps) !=
                (data['scene'],data['index'],data['source'],digest,list(data['stamps']))
                or any(k<=i or k%8 for k in stamps) or len(sensor['p'])!=204):
            raise ValueError('wrong packet')
        p, born = sensor['p'],sensor['meta'][:,0].bool()
        plans = propose(sensor,8)
        if len({int(t[0].sum()) for t in plans.values()})!=1:
            raise ValueError('different quotas')
        future = data['future']
        seen = torch.stack([support(v) for v in future])
        count = seen.sum(0)
        valid = count>0
        baseline = torch.stack([cost(composite(p,v)[0],v) for v in future])
        for key,(take,updated,score) in plans.items():
            k = key.replace('full','diag')
            compare = plans[k][0] if k!=key else plans['raw'][0]
            for actuate in (False,True):
                if key=='raw' and actuate:
                    continue
                points = updated if actuate else p
                losses = torch.stack([evaluate(points,born,take,v) for v in future])
                gain = ((baseline-losses)*seen).sum(0)/count.clamp_min(1)
                if not torch.isfinite(gain).all():
                    raise ValueError('nonfinite')
                stats.append(dict(scene=scene,index=i,ranking=key,refit=int(actuate),
                    actions=int(take.sum()), births=int((take&born).sum()),
                    changed_vs_raw=int((take&~plans['raw'][0]).sum()),
                    changed_vs_diag=int((take&~compare).sum()) if k!=key else 0,
                    valid=int(valid.sum()),seen_actions=int((valid&take).sum()),
                    profile_gain=float(score), gain_sum=float(gain.sum()),
                    positive=int((gain>1e-6).sum()),negative=int((gain< -1e-6).sum())))
    return stats


def run(cache, manifest, out, workers):
    with manifest.open() as f:
        rows = list(csv.DictReader(f))
    if len(rows)!=288 or len({(r['scene'],r['index']) for r in rows})!=288:
        raise ValueError('incomplete or duplicated windows')
    tasks = [(cache,rows[i::workers]) for i in range(workers)]
    with ProcessPoolExecutor(workers) as pool:
        stats = [r for block in pool.map(scene_part,tasks) for r in block]
    stats.sort(key=lambda r:(r['scene'],r['index'],r['ranking'],r['refit']))
    if len(stats)!=288*9:
        raise ValueError('incomplete arms')
    out.mkdir(exist_ok=False,parents=True)
    with (out/'paired.csv').open('x',newline='') as f:
        writer = csv.DictWriter(f,fieldnames=list(stats[0]),lineterminator='\n')
        writer.writeheader()
        writer.writerows(stats)
    table = []
    for scene in TRAIN:
        for key,refit in sorted({(r['ranking'],r['refit']) for r in stats}):
            group = [r for r in stats if (r['scene'],r['ranking'],r['refit'])==(scene,key,refit)]
            if len(group)!=96:
                raise ValueError('unequal scene sizes')
            total = lambda k: sum(r[k] for r in group)
            table.append(dict(scene=scene,ranking=key,refit=refit,windows=len(group),
                actions=total('actions'),births=total('births'),changed_vs_raw=total('changed_vs_raw'),
                changed_vs_diag=total('changed_vs_diag'),valid=total('valid'),
                seen_actions=total('seen_actions'),gain_per_site=total('gain_sum')/total('valid'),
                positive=total('positive'),negative=total('negative')))
    with (out/'decisions.csv').open('x',newline='') as f:
        writer = csv.DictWriter(f,fieldnames=list(table[0]),lineterminator='\n')
        writer.writeheader()
        writer.writerows(table)
    print('checked',len(stats),'window-arms',flush=True)


if __name__ == '__main__':
    ap=argparse.ArgumentParser(description=__doc__)
    for k in ('cache','manifest','out'):
        ap.add_argument(k,type=Path)
    ap.add_argument('--workers',type=int,default=6)
    run(**vars(ap.parse_args()))
