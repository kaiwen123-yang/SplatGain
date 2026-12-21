"""Pre-score inventory of input rows, actual edits and output geometry in all four map builds."""
import json,os
from pathlib import Path
import numpy as np
from experiments.v3j_protocol import verify,keep
from experiments.v3h_stream_report import read,publish
from splatgain.v3r_policy import NAMES,MAIN,LIMITED

C=Path(os.environ['COR'])
P=Path(__file__).resolve().parents[1]/'results/v3r'


def run():
    out=[]
    for n in [1,2,3,'all']:
        root=C/f'paths/{n}'
        base=C/f'maps/{n}'
        meta,_=verify(root)
        source=json.loads((base/'pack/sealed.json').read_text())
        with np.load(root/'track.npz') as t:cams=t['poses'][1::3]
        assert source['track']==meta['poses'] and source['inputs']==meta['inputs']
        names=['joint','direct','mlp']+MAIN if n=='all' else NAMES
        selections=read(base/'decisions.csv')
        assert len({v['sites'] for v in selections})==1 and {v['arm'] for v in selections}==set(names)
        for limited in ([False] if n=='all' else [False,True]):
            folder=C/('limit' if limited else 'maps')/str(n)/'maps'
            with np.load(folder/'background.npz') as z:
                assert np.array_equal(cams,z['anchors'])
                color=int(z['offsets'][-1])
            cohort=None
            per_group=None
            for a in (LIMITED if limited else names):
                key='limit_'+a if limited else a
                g=folder/key
                rec=json.loads((g/'done.json').read_text())
                assert rec['poses']==meta['poses'] and rec['sites']==selections[0]['sites']
                with np.load(base/f'maps/{a}/edit.npz') as z:
                    x,y=z['actions'],z['kept']
                    assert len(y)==meta['anchors'] and ((y<0)|(y==x)).all()
                    assert np.all((x>=0).sum(1)*2+(x>=4).sum(1)==64)
                    assert np.all((y>=0).sum(1)*2+(y>=4).sum(1)==48)
                    assert np.array_equal((y>=4).sum(1),(z['parents']>=0).sum(1))
                    assert int((z['undo']>=0).sum())==rec['restored']
                with np.load(g/'field.npz') as f:
                    assert np.array_equal(f['anchors'],cams)
                    counts=np.diff(f['offsets'])
                old=counts-(y>=4).sum(1)
                if per_group is None:per_group=old
                assert np.array_equal(per_group,old)
                assert rec['points']==counts.sum()==old.sum()+rec['new']
                if limited:
                    if cohort is None:cohort=rec['ids']
                    assert rec['ids']==cohort and rec['extra_points']==color and rec['points']+color<=1250000
                else:assert old.sum()==source['points']
                row=dict(fold=n,arm=key,inputs=meta['writes'],blocks=len(y),initial=rec['writes'],retained=rec['retained'],
                         preexisting=int(old.sum()),children=rec['new'],appearance=color,total=rec['points']+color,
                         refit=int((y==0).sum()),thin=int((y==1).sum()),wide=int((y==2).sum()),revoke=int((y==3).sum()),
                         split=int((y==4).sum()),child_target=int((y==5).sum()),negative_kept=rec['negative_kept'],
                         selected_groups=int((y>=0).sum()),switch=rec['switch'],relinearized=rec['relinearized'],accepted=rec['refined'])
                out.append(row)
                if a=='ttt':print(n,key,row['total'],row['accepted'],flush=True)
    assert len(out)==78
    publish(P,'inventory',out)


if __name__=='__main__':run()
