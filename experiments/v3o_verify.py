"""Verify all previous controls and reuse only byte-identical sealed predictions."""
from pathlib import Path
import os,json
from experiments.v3h_render import digest
from experiments.v3h_stream_report import read,publish
from experiments.v3j_protocol import queries


def run():
    base=Path(os.environ['BASE'])
    m=Path(os.environ['PRIOR'])
    rows=[]
    shared=count=0
    for p in (base/'run/scores').glob('*/*/summary.csv'):
        r,=read(p)
        if r['arm'] not in ('dual','joint','go'):continue
        ref,=read(m/p.relative_to(base))
        assert all(ref[k]==r[k] for k in ('map_sha','queries','track','views','valid','writes','mae_cm','ok10_pct','psnr'))
        for v in p.parent.glob('*.npz'):
            if (m/v.relative_to(base)).is_file() and v.samefile(m/v.relative_to(base)):count+=1;shared+=v.stat().st_size
        rows.append({k:r[k] for k in ['scene','arm','seed','writes','views','mae_cm','ok10_pct','psnr','queries','map_sha']})
    assert len(rows)==49
    for n in (1,2,3):
        for a in ('dual','joint','go'):
            d=base/f'corridor/maps/{n}/vis/{a}'
            prev=m/d.relative_to(base)
            meta,old=[json.loads((p/'rendered.json').read_text()) for p in (d,prev)]
            assert all(meta[k]==old[k] for k in ['model','views','missing','track','K','inputs'])
            r,=read(d/'summary.csv')
            prior,=read(prev/'summary.csv')
            for k in ['mae_cm','ok10_pct','psnr','valid']:assert abs(float(r[k])-float(prior[k]))<1e-6
            rows.append(dict(scene=f'lap{n}',arm=a,seed=0 if a=='go' else 11,writes=[2280,2358,2310][n-1],
                         views=r['views'],mae_cm=r['mae_cm'],ok10_pct=r['ok10_pct'],psnr=r['psnr'],
                         queries=meta['views'],map_sha=meta['model']))
            for i in queries(n):
                p=d/str(i)
                ref=prev/str(i)
                assert p.is_file()
                if not ref.is_file():continue
                if not p.samefile(ref) and digest(p)==digest(ref):
                    tmp=p.with_suffix('.approved')
                    os.link(ref,tmp)
                    tmp.replace(p)
                if p.samefile(ref):shared+=p.stat().st_size;count+=1
    publish(Path('results/v3o'),'references',sorted(rows,key=lambda r:(r['scene'],r['arm'],int(r['seed']))))
    print('checked',len(rows),'linked',count,shared)


if __name__=='__main__':run()
