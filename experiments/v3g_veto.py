"""Follow-up diagnostic: can the present and previous views veto harmful edits?"""
import argparse
from concurrent.futures import ProcessPoolExecutor
import csv
from pathlib import Path
from hashlib import sha256
import torch

from experiments.v3g_actions import TRAIN, propose, evaluate
from splatgain.v3_learn import composite
from splatgain.v3b_learn import support, cost


def masks(x):
    # Frozen capacity. No replacements for vetoed proposals.
    plans = propose(x,8)
    p, born = x['p'], x['meta'][:,0].bool()
    def benefit(v):
        return cost(composite(p,v)[0],v)-evaluate(p,born,torch.ones_like(born),v)
    current, old = benefit(x['cur']), benefit(x['old'])
    history = support(x['old'])
    positive = support(x['cur']) & (current>0.)
    rules = dict(all=torch.ones_like(positive), current=positive,
                 no_old_harm=positive & (~history | (old>=0.)),
                 two_support=positive & history & (old>0.))
    return {(key,rule):plans[key][0]&gate for key in ('raw','joint_diag','joint_full')
            for rule,gate in rules.items()}


@torch.no_grad()
def compute(task):
    torch.set_num_threads(1)
    folder,rows = task
    results = []
    for r in rows:
        sc,i = r['scene'],int(r['index'])
        if sc not in TRAIN:
            raise ValueError('wrong split')
        d = torch.load(folder/sc/f'{i:06}.pt',weights_only=True,map_location='cpu')
        x = d['sensor']
        if (d['source']!=r['track_sha'] or d['scene']!=sc or d['index']!=i or
                sha256(x['ids'].numpy().tobytes()).hexdigest()!=r['ids_sha'] or
                list(d['stamps'])!=[int(r[k]) for k in ('one','two','four') if r[k]]):
            raise ValueError('changed source')
        actions = masks(x)
        p, born = x['p'],x['meta'][:,0].bool()
        future = d['future']
        observed = torch.stack([support(v) for v in future])
        seen = observed.any(0)
        benefit = torch.stack([cost(composite(p,v)[0],v)-evaluate(p,born,torch.ones_like(born),v)
                               for v in future])
        gain = (observed*benefit).sum(0)/observed.sum(0).clamp_min(1)
        if not torch.isfinite(gain).all():
            raise ValueError('nonfinite')
        for (key,rule),keep in actions.items():
            a = keep & seen
            g = gain[a]
            results.append(dict(scene=sc,index=i,ranking=key,rule=rule,
                eligible=int(seen.sum()), proposed=int(keep.sum()), witnessed=int(a.sum()),
                harm=int((g< -1.e-6).sum()), repair=int((g>1.e-6).sum()),
                reject_birth=int((keep&born).sum()), birth_gain=float(gain[a&born].sum()),
                split_gain=float(gain[a&~born].sum()), gain=float(g.sum()),
                losses=float(g.clamp_max(0.).sum())))
    return results


def run(cache,manifest,baseline,out):
    with manifest.open() as f:
        rows = list(csv.DictReader(f))
    with baseline.open() as f:
        frozen = {(r['scene'],int(r['index']),r['ranking']):r for r in csv.DictReader(f)
                  if r['refit']=='0'}
    with ProcessPoolExecutor(6) as pool:
        data = [r for part in pool.map(compute,[(cache,rows[k::6]) for k in range(6)]) for r in part]
    if len(data)!=288*12 or len({(r['scene'],r['index'],r['ranking'],r['rule']) for r in data})!=len(data):
        raise ValueError('wrong window set')
    for r in data:
        if r['rule']=='all':
            old = frozen[r['scene'],r['index'],r['ranking']]
            if (abs(r['gain']-float(old['gain_sum']))>0.0002 or
                    r['proposed']!=int(old['actions']) or r['eligible']!=int(old['valid'])):
                raise ValueError('unfiltered replay mismatch')
    output = []
    for scene,rank,rule in sorted({(r['scene'],r['ranking'],r['rule']) for r in data}):
        subset = [r for r in data if (r['scene'],r['ranking'],r['rule'])==(scene,rank,rule)]
        m = {k:sum(r[k] for r in subset) for k in list(subset[0])[4:]}
        output.append(dict(scene=scene,ranking=rank,rule=rule,**m,
                           gain_per_site=m['gain']/m['eligible']))
    with out.open('x',newline='') as stream:
        w = csv.DictWriter(stream,fieldnames=list(output[0]),lineterminator='\n')
        w.writeheader()
        w.writerows(output)
    print('verified unfiltered controls, rows',len(data))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for name in ('cache','manifest','baseline','out'):
        p.add_argument(name,type=Path)
    run(**vars(p.parse_args()))
