"""Compare all arms on exactly matching authorized camera blocks and proposal rows."""
from argparse import ArgumentParser
from pathlib import Path
import json
from hashlib import sha256
import numpy as np
from experiments.v3h_stream_report import read,publish


def check(phase,root,models):
    records=[]
    for i in (1,2,3):
        folder=root/str(i)/'maps'
        arms=['direct','split','mlp']+(['act','site','tied'] if phase=='new' else [])
        base=None
        ids=None
        for arm in arms:
            meta=json.loads((folder/arm/'done.json').read_text())
            if arm!='direct' and meta['model']!=models['mlp' if arm=='mlp' else 'split']:
                raise ValueError('wrong model')
            with np.load(folder/arm/'edit.npz') as z:
                acts,sites,removed=z['actions'],z['candidates'],z['withdrawals']
            if (len(sites)!=meta['groups'] or sites.shape!=acts.shape or acts.shape[1]!=204
                    or not ((acts>0).sum(1)==64).all() or not np.array_equal(removed>=0,acts==1)
                    or sha256(sites.astype('<i8').tobytes()).hexdigest()!=meta['sites']):
                raise ValueError('candidate population')
            if ids is None:ids,base,first=sites,acts,meta
            if not np.array_equal(sites,ids) or any(meta[k]!=first[k] for k in ('points','poses','inputs')):
                raise ValueError('unmatched histories')
            enters=int(((base==0)&(acts>0)).sum())
            changes=int(((base>0)&(acts>0)&(base!=acts)).sum())
            if (arm=='act' and enters) or (arm=='site' and changes):raise ValueError('leak')
            for n,k in enumerate(('restore','narrow','broaden','refit'),1):
                if meta[k]!=int((acts==n).sum()):raise ValueError('miscount')
            records.append(dict(phase=phase,**meta,replaced=enters,common_swap=changes))
    return records


if __name__=='__main__':
    p=ArgumentParser(description=__doc__)
    p.add_argument('root',type=Path)
    p.add_argument('manifest',type=Path)
    a=p.parse_args()
    models={r['arm']:r['model'] for r in read(a.manifest) if r['seed']=='11'}
    records=check('old',a.root/'old',models)+check('new',a.root,models)
    publish(a.root,'edits',records)
    for r in records:
        if r['version']=='split':print(r['phase'],r['fold'],r['edited'],r['restore'],r['replaced'],r['common_swap'])
