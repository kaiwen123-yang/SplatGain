"""Add LPIPS on saved native RGB with parity checks. Does not load external runtime."""
import argparse

import json
from pathlib import Path
import cv2
import numpy as np
import torch

from experiments.v3_bench import save, read
from splatgain.v3.metrics import perception, pool
from splatgain.v3.tum import pairs, role


def collect(a):
    cv2.setNumThreads(1)
    torch.set_num_threads(2)
    lp = perception(a.device)
    packets, _ = pairs(a.root)
    expected = [i for i in range(len(packets)) if role(i, 40) == 'query']
    master, details, receipts, attempts = [], [], [], []
    for key in a.runs:
        path = a.source/key
        kinds = ['reopen'] if key.endswith('_reopen') else ['original', 'complete']
        for mode in [v+'_'+s for v in kinds for s in ('rgb', 'dn')]:
            r = json.loads((path/(mode+'.json')).read_text())
            if r['scene'] != a.root.name or r['mode'] != mode:
                raise ValueError('wrong dataset or arm')
            meta = dict(sequence=r['scene'], poses=r['poses'], method=mode, attempt=key,
                        post=int(r.get('refine', key not in ('given', 'adj2'))))
            receipts.append({**meta, **r})
            attempts.append({**meta, 'sent': len(r['ids']), 'status': r['status'],
                             'error': r.get('error', ''), 'integrated': r.get('integrated', ''),
                             'reopened': r.get('reopened', '')})
            if r['status'] == 'failed':
                continue
            if r['status'] != 'ok':
                raise ValueError('unknown status')
            lpips = {}
            for prefix in ['', 'bounded_']:
                summary, = [v for v in read(path/(prefix+'summary.csv')) if v['mode'] == mode]
                rows = [v for v in read(path/(prefix+'views.csv')) if v['mode'] == mode]
                if [int(v['index']) for v in rows] != expected:
                    raise ValueError('unpaired held queries')
                for v in rows:
                    if v['status'] != 'ok':
                        continue
                    i = int(v['index'])
                    if i not in lpips:
                        q = cv2.imread(str(a.root/json.loads(packets[i][2])['rgb']))[:, :, ::-1]/255.
                        x = cv2.imread(str(a.gallery/key/mode/f'{i}.png'))[:, :, ::-1]/255.
                        if abs(np.square(x-q).sum()-float(v['sse'])) > .1:
                            raise ValueError('native view differs from scored image')
                        lpips[i] = lp(x, q)
                    v['lpips_squeeze'] = lpips[i]
                tag = dict(**meta, projection='bounded' if prefix else 'raw')
                score = pool(rows)
                if not np.isclose(float(summary['psnr_db']), score['psnr_db']):
                    raise ValueError('aggregate mismatch')
                master.append(dict(**tag, sent=len(r['ids']), integrated=r['integrated'],
                                   reload_mae8=summary['reload_mae8'], wall_s=r['wall_s'], **score))
                details.extend([{**tag, **v} for v in rows])
            print(key, mode, flush=True)
    save(a.output/'attempts.csv', attempts)
    if master:
        save(a.output/'mapping.csv', master)
        save(a.output/'views.csv', details)
    (a.output/'receipts.json').write_text(json.dumps(receipts, separators=(',', ':'))+'\n')


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    for param in ('root', 'gallery', 'source', 'output'):
        p.add_argument('--'+param, type=Path, required=True)
    p.add_argument('--device', default='cpu')
    p.add_argument('--runs', nargs='+', required=True)
    collect(p.parse_args())
