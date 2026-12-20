"""Cross-check fold-specific contributors, revision history, map anchors and held-out reviews."""
from argparse import ArgumentParser
from pathlib import Path
import json
import csv
import numpy as np
from experiments.v3j_protocol import verify,keep,LAPS
from experiments.v3e_paired import save


def audit(folder,model=False):
    output=[]
    for n in LAPS:
        p=folder/'splits'/str(n)
        meta,_=verify(p)
        root=folder/str(n)
        ledger=root/'ledger'
        rec=json.loads((ledger/'sealed.json').read_text())
        keys=keep(n)
        allowed=set(keys)
        if (meta['poses']!=rec['trajectory'] or meta['inputs']!=rec['input_sha'] or
                rec['writes']!=len(keys) or meta['prior']!=rec['prior']):
            raise ValueError('input mismatch')
        observed=set()
        checks=0
        for i in keys[1::3]:
            with np.load(ledger/f'{i}.npz') as f:
                src=f['ids']
                if src[0]!=i or i+5 in src or i-3 not in src or i+3 not in src or not set(src)<=allowed:
                    raise ValueError('cross-fold source')
                observed.update(src)
                checks+=int(i+5 in allowed)
        if observed!=allowed:
            raise ValueError('lost input')
        if model:
            m=root/'maps'
            stats=json.loads((m/'evidence/done.json').read_text())
            if stats['calls']!=len(keys)//3 or stats['sites']!=204*stats['calls']:
                raise ValueError('wrong number of interventions')
            with (m/'evidence/updates.csv').open() as f:
                for k,r in zip(keys[1::3],csv.DictReader(f),strict=True):
                    if int(r['anchor'])!=k or (k+5 not in allowed and any(int(r[v]) for v in ('accepted','withdrawn'))):
                        raise ValueError('held-out review')
            output.append(dict(fold=n,reviews=checks,**stats))
        else:
            with np.load(p/'track.npz') as f:
                cams=f['poses'][1::3]
            for label in ('single/field','fused/field','background'):
                with np.load(root/'maps'/(label+'.npz')) as f:
                    if not np.array_equal(f['anchors'],cams):
                        raise ValueError('map mismatch')
            output.append(dict(eligible_reviews=checks,**rec))
    return output


if __name__=='__main__':
    p=ArgumentParser(description=__doc__)
    p.add_argument('folder',type=Path)
    p.add_argument('out',type=Path)
    p.add_argument('--model',action='store_true')
    a=p.parse_args()
    save(a.out,audit(a.folder,a.model))
