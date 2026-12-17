"""Validate each interleaved series before making any cross-sequence comparison."""
from argparse import ArgumentParser
import json
from pathlib import Path
from statistics import mean,median
import math

import numpy as np
from experiments.v3b_report import read,save
from experiments.v3c_score import summarize,ORDER,PERF,AXES
from experiments.v3c_series import PLAN

MAIN=tuple(s for s in PLAN if not s.endswith('_recovery'))
ROOT=Path(__file__).resolve().parents[1]/'results/v3c'
INDICATORS=AXES+PERF+['moment_cm','raw_cm']
HIGH={'psnr_db','ssim','ok2_pct','ok5_pct','ok10_pct','edge2_pct','edge5_pct','edge10_pct','fps','rgb_fps'}


def split(rows):
    result=[[] for _ in ORDER]
    for r in rows:
        t=int(r['trial'])
        if r['method']!=ORDER[t]:
            raise ValueError('changed trial order')
        result[t].append(r)
    return result


def close(a,b):
    if not math.isclose(float(a),float(b),rel_tol=1e-8,abs_tol=1e-9):
        raise ValueError(('inconsistent score',a,b))


def verify(scene,folder,plan):
    runs=read(folder/'runs.csv')
    writes=int(plan['writes'])
    n=int(plan['queries'])
    expected=list(summarize(runs,writes,n))
    summary=read(folder/'summary.csv')
    for reference,stored in zip(expected,summary,strict=True):
        for k in INDICATORS[:-2]:
            close(reference[k],stored[k])
    desk=scene=='1_desk'
    if desk:
        variant='equal'
        receipts=json.loads((folder/'receipt.json').read_text())
    else:
        m,=read(folder/'manifest.csv')
        if any(m[k]!=v for k,v in plan.items()):
            raise ValueError('changed registration')
        variant=m['variant']
        if variant!=folder.name or float(m['parity'])>1.:
            raise ValueError('bad readout')
        receipts=json.loads((folder/'receipts.json').read_text())
    control=json.loads((ROOT/'desk/receipt.json').read_text())['measured/01_go']
    speed=split(read(folder/'render.csv'))
    samples=split(read(folder/'memory.csv'))
    views=split(read(folder/'views.csv'))
    raw=read(folder/'raw.csv')
    moments=read(folder/'mean_depth.csv') if desk else [r for r in raw if r['mode']=='moment']
    raw=[r for r in raw if r.get('mode','raw')=='raw']
    gaps={int(j) for j in plan['reference_gaps'].split()}
    requested=list(range(39,int(plan['pairs']),40))
    queries=[i for i in requested if i not in gaps]
    ids=[i for i in range(0,int(plan['pairs']),8) if str(i) not in plan['pose_gaps'].split()]
    frame_lists=[]
    pixel_sets=[]
    for j,item in enumerate(runs):
        if (item['track']!=plan['track'] or item['device']!='NVIDIA RTX PRO 6000 Blackwell Server Edition'
                or int(item['cores'])!=8 or int(item['poll_ms'])!=10):
            raise ValueError('changed tracking, hardware or monitor')
        if item['method']=='go':
            rec=receipts[('measured/' if desk else '')+f'{j:02}_go']
            if (rec['config']!=control['config'] or rec['source']!=control['source']
                    or (variant=='equal' and rec['binary']!=control['binary'])
                    or rec['integrated_ids']!=ids or rec['dropped_ids']
                    or rec['ply']!=item['map_sha'] or not rec['refine']):
                raise ValueError('GOFusion packet or model mismatch')
        if int(item['scored'])!=len(queries) or int(item['queries'])!=len(requested):
            raise ValueError('lost query')
        if len(samples[j])!=int(item['samples']) or max(int(q['gpu_clients']) for q in samples[j])!=1:
            raise ValueError('GPU concurrency')
        close(item['gpu_mib'],max(int(q['device_bytes']) for q in samples[j])/2**20-float(item['idle_mib']))
        close(item['fps'],writes/float(item['elapsed_s']))
        close(item['rgb_ms'],median(float(q['host_rgb_ms']) for q in speed[j]))
        frame_lists.append(tuple(int(q['index']) for q in speed[j]))
        if len(set(frame_lists[j]))!=int(plan['references']):
            raise ValueError('unmatched RGB samples')
        for mode in (['bounded','raw'] if desk else ['bounded','raw','moment']):
            part=[q for q in views[j] if q['mode']==mode]
            indices=[int(q['index']) for q in part]
            ok=[q for q in part if q['status']=='ok']
            if indices!=requested or [int(q['index']) for q in ok]!=queries:
                raise ValueError('missing reference evidence')
            pixel_sets.append(tuple(int(q['valid']) for q in ok))
            if any(sum(int(q[k]) for k in ('near','far','ok10','miss'))!=int(q['valid']) for q in ok):
                raise ValueError('incomplete depth partition')
            stored=item if mode=='bounded' else (moments if mode=='moment' else raw)[j]
            if int(stored['trial'])!=j:
                raise ValueError('wrong readout order')
            close(stored['hit_l1_cm'],100*sum(float(q['l1_sum_m']) for q in ok)/sum(int(q['hit']) for q in ok))
            close(stored['ok2_pct'],100*sum(int(q['ok2']) for q in ok)/sum(pixel_sets[-1]))
        if moments[j]['hits']!=item['hits']:
            raise ValueError('different moment mask')
    if len(set(frame_lists))!=1 or len(set(pixel_sets))!=1:
        raise ValueError('comparison used different support')
    paired=read(folder/'paired.csv')
    for idx in range(4):
        part=[q for q in paired if int(q['pair'])==idx]
        if [int(q['index']) for q in part]!=queries:
            raise ValueError('unmatched common-hit views')
        hits=sum(int(q['common']) for q in part)
        for method in ('sg','go'):
            r,=[q for q in runs[2*idx:2*idx+2] if q['method']==method]
            if any(q[method+'_trial']!=r['trial'] for q in part):
                raise ValueError('wrong comparison pair')
            close(r['common_cm'],100*sum(float(q[method+'_m']) for q in part)/hits)
    for result in expected:
        method=result['method']
        result['raw_cm']=mean(float(r['hit_l1_cm']) for r in raw if r['method']==method)
        result['moment_cm']=mean(float(r['hit_l1_cm']) for r in moments if r['method']==method)
        result['common_lower_views']=sum(float(q[method+'_m'])<float(q['go_m' if method=='sg' else 'sg_m']) for q in paired)
        result['input_pairs']=int(plan['pairs'])
        result['scored']=len(queries)
        result['scheduled']=int(plan['scheduled'])
        result['seen']=int(runs[0]['seen']) if method=='sg' else ''
        result['go_keyframes']=median(int(q['keyframes']) for q in runs if q['method']=='go') if method=='go' else ''
        result.update(scene=scene,variant=variant,category='recovery' if scene not in MAIN else 'standard' if variant=='equal' else 'diagnostic')
    return expected


def differences(rows):
    result=[]
    for scene in dict.fromkeys(r['scene'] for r in rows):
        a,b=[r for r in rows if r['scene']==scene]
        if a['method']!='sg' or b['method']!='go' or a['variant']!=b['variant']:
            raise ValueError('unpaired scenario')
        line=dict(scene=scene,variant=a['variant'],category=a['category'])
        for k in INDICATORS:
            line[k+'_sg']=a[k]
            line[k+'_go']=b[k]
            line[k+'_diff']=a[k]-b[k]
            line[k+'_ratio']=a[k]/b[k] if b[k] else ''
        result.append(line)
    return result


def aggregate(rows):
    main=[r for r in rows if r['category']=='standard']
    if not main or len({r['scene'] for r in main})!=len(main):
        raise ValueError('repeated or absent main scene')
    output=[]
    for k in INDICATORS:
        a=mean(r[k+'_sg'] for r in main)
        b=mean(r[k+'_go'] for r in main)
        wins=sum((1 if k in HIGH else -1)*r[k+'_diff']>0 for r in main)
        output.append(dict(metric=k,scenes=len(main),sg=a,go=b,diff=a-b,ratio=a/b if b else '',
                           sg_better=wins if k not in ('points','map_mib') else ''))
    return output


def collect(root=ROOT):
    plan={r['scene']:r for r in read(root/'series/plan.csv')}
    rows=verify('1_desk',root/'desk',plan['1_desk'])
    for scene in PLAN:
        if scene=='1_desk':
            continue
        for variant in ('equal','reopen'):
            folder=root/'series'/scene/variant
            if (folder/'summary.csv').exists():
                rows.extend(verify(scene,folder,plan[scene]))
    return rows


if __name__=='__main__':
    parser=ArgumentParser(description=__doc__)
    parser.add_argument('--out',type=Path,required=True)
    args=parser.parse_args()
    rows=collect()
    comparisons=differences(rows)
    summary=aggregate(comparisons)
    args.out.mkdir(exist_ok=True,parents=True)
    save(args.out/'detail.csv',rows)
    save(args.out/'contrasts.csv',comparisons)
    save(args.out/'macro.csv',summary)
