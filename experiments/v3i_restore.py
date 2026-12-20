"""Reapply every actual source retraction on the frozen graph. Verify before/after state."""
from argparse import ArgumentParser
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import csv
import hashlib
import json
import numpy as np

from experiments.v3i_map import load_block,ledger_input
from splatgain.v3i_fusion import SourceState
from experiments.v3e_paired import save


def audit(ledger,updates):
    ids,offsets,metadata=ledger_input(ledger)
    selected=np.load(updates/'removed_anchor_rows.npy',allow_pickle=False)
    if (np.any(selected<0) or np.any(selected>=offsets[-1]) or len(np.unique(selected))!=len(selected)):
        raise ValueError('bad retraction IDs')
    selected.sort()
    with (updates/'updates.csv').open() as f:
        edits=list(csv.DictReader(f))
    if [int(r['anchor']) for r in edits]!=ids:
        raise ValueError('changed packet order')
    def block(j):
        i=ids[j]
        table,T,K,old,stale,conflicts=load_block(ledger/f'{i}.npz')
        state=SourceState(table)
        base,count,total=state.read()
        index=np.searchsorted(selected,offsets[j:j+2])
        rows=selected[index[0]:index[1]]-offsets[j]
        if len(rows)!=int(edits[j]['revoked']):
            raise ValueError('bad decision count')
        moved=tint=0.
        if len(rows):
            receipt=state.withdraw(i,rows,generation=0)
            change,n,w=state.read()
            if not np.array_equal(n[rows],count[rows]-1) or np.any(n==0):
                raise ValueError('count mismatch')
            # Independent weighted mean excluding this source. Verify geometry and colour.
            weight=table.weight[1:,rows].astype('d')
            manual=(weight[...,None]*table.values[1:,rows]).sum(0)/weight.sum(0)[:,None]
            if not np.allclose(change[rows],manual,rtol=2e-6,atol=2e-6):
                raise ValueError('not the physical leave-one-out value')
            moved=np.linalg.norm(change[rows,:3]-base[rows,:3],axis=1).sum()
            tint=np.abs(change[rows,3:]-base[rows,3:]).mean(1).sum()
            state.restore(receipt)
        after=state.read()
        if any(not np.array_equal(u,v) for u,v in zip((base,count,total),after,strict=True)):
            raise ValueError('failed round trip')
        return len(rows),int(len(rows)>0),len(count),float(moved),float(tint)
    with ThreadPoolExecutor(4) as pool:
        events=list(pool.map(block,range(len(ids))))
    removed,groups,n,moved,tint=np.array(events).sum(0)
    if removed!=json.loads((updates/'done.json').read_text())['revoked'] or not removed:
        raise ValueError('missing events')
    return dict(groups=len(ids),changed_groups=int(groups),points=int(n),withdrawals=int(removed),
                mean_motion_mm=moved*1000/removed,mean_rgb_l1=tint/removed,restore_mismatch=0)


if __name__=='__main__':
    p=ArgumentParser(description=__doc__)
    p.add_argument('ledger',type=Path)
    p.add_argument('updates',type=Path)
    p.add_argument('out',type=Path)
    a=p.parse_args()
    record=audit(a.ledger,a.updates)
    save(a.out,[record])
    print(record)
