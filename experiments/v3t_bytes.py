"""Separate delivered file size from the bytes needed to reproduce a development run."""
import json,os
from pathlib import Path
from statistics import mean
from experiments.v3h_render import digest
from experiments.v3t_forks import PUB,read,publish,DATA

def run():
    C=Path(os.environ['COR'])
    bank=DATA.parent/'boards'
    seals={(int(r['fold']),r['arm']):r for r in read(PUB/'corridor_receipts.csv')}
    rows=[]
    for n in (1,2,3):
        base=C/f'maps/{n}'
        for arm in ('selective','limit_selective','ddd','limit_ddd','go'):
            d=seals[n,arm]
            short=arm.startswith('limit_')
            folder=C/('limit' if short else 'maps')/str(n)/'maps'
            ours=arm.endswith('selective')
            if arm=='go':
                path=base/'GOFusion.ply'
                extra=weight=0
                tag='PLY'
            else:
                path=(bank/str(n) if ours else folder)/arm/'field.npz'
                extra=(folder/'background.npz').stat().st_size
                weight=(DATA/'fit/selective_11/model.pt').stat().st_size if ours else 0
                tag='NPZ'
            assert digest(path)==d['model']
            if ours:
                assert digest(DATA/'fit/selective_11/model.pt')==json.loads((path.parent/'done.json').read_text())['model']
            source=sum(p.stat().st_size for p in (base/'pack').glob('*.npz')) if arm!='go' else None
            rows.append(dict(fold=n,arm=arm,format=tag,geometry_bytes=path.stat().st_size,background_bytes=extra,
                         delivered_map_bytes=path.stat().st_size+extra,update_weight_bytes=weight,
                         offline_source_pack_bytes=source,sha256=d['model']))
    publish(PUB,'map_bytes',rows)
    for arm in ('selective','limit_selective','ddd','limit_ddd','go'):
        q=[t for t in rows if t['arm']==arm]
        print(arm,[round(mean(t[k] for t in q)/1.e6,4) for k in ('delivered_map_bytes','update_weight_bytes')])
if __name__=='__main__':run()
