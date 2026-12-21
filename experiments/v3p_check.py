"""Verify the topology accounting on the first complete seven-sequence direct control."""
from pathlib import Path
import os,json
import numpy as np
from experiments.v3h_stream_report import read,publish
from experiments.v3p_protocol import PUB,DATA,SCENES,digest
from splatgain.seedmap import SeedMap


def check(d,a):
    receipt=json.loads((d/'done.json').read_text())
    assert digest(d/'events.csv')==receipt['events'] and digest(d/'lineage.npz')==receipt['lineage']
    assert digest(d/'motion.npz')==receipt['poses']
    ev=read(d/'events.csv')
    data=SeedMap.load(d/'map.npz')
    assert data.fingerprint==receipt['output_sha'] and data.frames//2==len(ev)
    with np.load(d/'lineage.npz') as z:records=z['child']
    assert len(records)==len(np.unique(records[:,1]))==sum(int(t['new']) for t in ev)
    if len(records):
        assert (records[:,1]<len(data.counts)).all() and (records[:,2]<records[:,1]).all()
        assert (records[:,3]<=records[:,0]).all()
    for j,t in enumerate(ev):
        assert int(t['tail'])==(j==len(ev)-1)
        old,children=int(t['old']),int(t['new'])
        assert int(t['writes'])==int(t['initial_old'])+int(t['initial_new'])
        assert int(t['retained'])==old+children
        assert int(t['rolled'])==int(t['old_rolled'])+int(t['new_rolled'])==int(t['writes'])-old-children
        if a!='motion':
            assert int(t['writes'])==64 and old+children==(64 if int(t['tail']) else 48)
            if a in ('adaptive','flexmlp','flexdirect','freebirth'):
                assert children%2==0 and children<=(20 if int(t['tail']) else 16)
                assert int(t['initial_new'])>=children and int(t['initial_new'])<=20
                assert int(t['initial_new'])%2==0
            else:assert children==(0 if a in ('old','directold','mlpold') else 8 if int(t['tail']) else 6)
        else:assert not int(t['writes'])
    return receipt,ev,int((data.counts[records[:,1]]>1).sum()) if len(records) else 0


def main():
    rows=[]
    for s in SCENES:
        d=DATA/f'maps/{s}/direct_0'
        r,ev,seen=check(d,'direct')
        b,=read(DATA/f'scores/{s}/direct_0/summary.csv')
        assert b['map_sha']==r['output_sha']
        rows.append(dict(scene=s,windows=len(ev),**{k:sum(int(t[k]) for t in ev) for k in
                         ('writes','rolled','retained','initial_old','initial_new','old','new','source_undo',
                          'shifted','children_moved','old_moved')},child_reobserved=seen,ok10_pct=b['ok10_pct'],
                          mae_cm=b['mae_cm'],psnr=b['psnr'],map_sha=b['map_sha']))
    publish(PUB,'direct_check',rows)
    print({k:sum(t[k] for t in rows) for k in rows[0] if type(rows[0][k])==int})


if __name__=='__main__':main()
