"""Verify independent folds, external receipts and the common point ceiling."""
import os,json,sys
from pathlib import Path
from experiments.v3j_score import collect
from experiments.v3h_stream_report import publish,read
from experiments.v3l_external import BINARY
from experiments.v3h_render import digest

PUB=Path('results/v3l')
COR=Path(os.environ['COR'])


def compact():
    arms=['limit_'+s for s in ['trace','direct','split','pool','none']]
    rows=collect(COR/'limit',arms,control=arms[0])
    receipts=[]
    for n in [1,2,3]:
        admissions=None
        base=COR/'limit'/str(n)
        previous,=[v for v in read(Path('results/v3k/admission.csv')) if v['fold']==str(n) and v['version']=='limit_split']
        full=json.loads((COR/f'maps/{n}/vis/trace/rendered.json').read_text())
        for key in arms:
            info=json.loads((base/'maps'/key/'done.json').read_text())
            meta=json.loads((base/'vis'/key/'rendered.json').read_text())
            if any(meta[k]!=full[k] for k in ('inputs','track','views','K','queries','missing','gsplat','fold')):
                raise ValueError('unmatched projection')
            if (info['ids']!=previous['ids'] or info['points']+info['extra_points']>1250000
                    or info['edits']!=(0 if key=='limit_none' else 64*info['groups'])):
                raise ValueError('admission or budget mismatch')
            state=[info[k] for k in ('poses','inputs','ids','points','extra_points')]
            if admissions is None:admissions=state
            if admissions!=state:raise ValueError('admitted points differ')
            receipts.append(info)
    publish(PUB,'admission',receipts)
    publish(PUB,'limited',rows)
    return rows


def external():
    base=COR/'maps'
    receipt=[]
    for n in [1,2,3]:
        folder=COR/f'gofusion/input/{n}'
        info=json.loads((base/str(n)/'go.json').read_text())
        reference=json.loads((COR/f'sg-v3k/center/splits/{n}/sealed.json').read_text())
        camera=folder/'mav0/gt_trajectory.csv'
        model=base/str(n)/'GOFusion.ply'
        if (info['app']!=BINARY or info['csv']!=digest(camera) or info['sha']!=digest(model)
                or any(info[k]!=reference[k] for k in ('inputs','poses','writes','fold'))):
            raise ValueError('incorrect external inputs')
        receipt.append(info)
    rows=collect(base,['trace','split','direct','pool','noedge','group','go','trace_colour','split_colour',
                       'direct_colour','pool_colour'],control='trace')
    publish(PUB,'go_corridor',receipt)
    publish(PUB,'corridor',rows)
    return rows


if __name__=='__main__':
    rows=compact() if '--limit' in sys.argv else external()
    for v in rows:
        if not v['fold']:
            print(v['arm'],round(v['geometry']+v['colour']),*[round(v[k],6) for k in
                  ('mae_cm','miss_pct','ok10_pct','psnr','ssim','lpips')])
