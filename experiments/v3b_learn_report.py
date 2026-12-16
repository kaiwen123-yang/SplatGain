"""Validate pairings and pool intact delayed-edit readouts. Standard library only."""
from argparse import ArgumentParser
from collections import defaultdict
import csv
from math import isfinite,log10
from pathlib import Path
from statistics import mean,median

from experiments.s9_report import read,save

METHODS = ('geo','plain','mlp','no_history','wrong_visibility','short')
SEEDS = (11,29,47)
BASE = ('seed','analytic','adam','lm')
METRICS = ('hit_l1_cm','delta_hit_cm','delta_common_cm','ok2','ok5','ok10',
           'edge2','near','far','miss','psnr_db','points')
ACTIONS = ('keep','edited','drop','split','rejected_birth','requested_wait','pending','stale',
           'checked','unseen','accepted','withdrawn','undone_splits','accepted_splits',
           'accepted_drops','over_budget')
COUNTS = dict(desk=(72,14),xyz=(99,19),desk2=(78,15),room=(169,33))


def pool(rows,control):
    if len(rows)!=len(control):
        raise ValueError('query count changed')
    for r,b in zip(rows,control,strict=True):
        for k in ('index','readout','all_rays','edge_rays','channels'):
            if r[k]!=b[k]:
                raise ValueError('evaluation support changed')
        if int(r['hit'])+int(r['all_miss'])!=int(r['all_rays']):
            raise ValueError('query misses do not balance')
        if int(r['all_ok2'])-int(b['all_ok2'])!=int(r['repairs2'])-int(r['harms2']):
            raise ValueError('unexplained fine depth change')
    total = lambda k:sum(float(r[k]) for r in rows)
    baseline = lambda k:sum(float(r[k]) for r in control)
    rays = total('all_rays')
    l1 = 100*total('abs_m')/total('hit')
    value = dict(queries=len(rows),rays=int(rays),hit=int(total('hit')),
                 common=int(total('common')),hit_l1_cm=l1,
                 delta_hit_cm=l1-100*baseline('abs_m')/baseline('hit'),
                 delta_common_cm=100*(total('common_abs_m')-total('ref_common_abs_m'))/
                                  total('common'),
                 **{k:100*total('all_'+k)/rays for k in ('ok2','ok5','ok10','near','miss')},
                 far=100*(total('hit')-total('all_ok10')-total('all_near'))/rays,
                 edge2=100*total('edge_ok2')/total('edge_rays'),
                 psnr_db=10*log10(total('channels')/total('sse')),
                 repairs2=int(total('repairs2')),harms2=int(total('harms2')))
    if not all(isfinite(v) for v in value.values()):
        raise ValueError('nonfinite scores')
    return value


def average(rows,out):
    groups = defaultdict(list)
    for r in rows:
        key = r['scene'],r['method'],r['policy'],r['readout']
        groups[key].append(r)
    pooled = []
    for (scene,method,policy,reader),group in groups.items():
        if len({r['seed'] for r in group})!=len(group):
            raise ValueError('repeated seed')
        record = dict(scene=scene,method=method,policy=policy,readout=reader,runs=len(group),
                      **{k:round(mean(r[k] for r in group),7) for k in METRICS},
                      better_common=sum(r['delta_common_cm']<0 for r in group),
                      better_hit=sum(r['delta_hit_cm']<0 for r in group))
        pooled.append(record)
        if reader=='bounded':
            print(scene,method,policy,record['runs'],*(round(record[k],5) for k in
                  ('hit_l1_cm','delta_common_cm','ok2','near','miss','psnr_db')))
    save(out/'summary.csv',rows)
    save(out/'mean.csv',pooled)


def fits(a):
    logs,curves = [],[]
    seen = {}
    for method in METHODS:
        for seed in SEEDS:
            job = f'{method}_{seed}'
            path = a.source/job
            rows = read(path/'steps.csv')
            if not (path/'model.pt').is_file() or not (path/'resume.pt').is_file():
                raise ValueError('incomplete checkpoint')
            pattern = [(r['scene'],r['sample']) for r in rows]
            if len(rows)!=288 or len(set(pattern))!=288 or seen.setdefault(seed,pattern)!=pattern:
                raise ValueError('training selection mismatch')
            if any(int(r['step'])!=i for i,r in enumerate(rows,1)):
                raise ValueError('discontinuous optimizer log')
            complete = [s.split() for s in path.with_suffix('.log').read_text().splitlines()
                        if s.startswith('complete ')][-1]
            if int(complete[1])!=43219890:
                raise ValueError('parameter budget changed')
            meta = dict(method=method,seed=seed)
            for j in range(0,len(rows),32):
                part = rows[j:j+32]
                curves.append(dict(**meta,begin=j+1,end=j+len(part),
                                   **{k:mean(float(r[k]) for r in part)
                                      for k in rows[0] if k not in ('step','scene','sample')}))
            logs.append(dict(**meta,parameters=int(complete[1]),steps=len(rows),
                             peak_bytes=int(complete[2]),concurrent_seconds=float(complete[3]),
                             loss_first32=curves[-9]['loss'],loss_last32=curves[-1]['loss'],
                             max_gradient=max(float(r['grad_norm']) for r in rows),
                             wait_first32=curves[-9]['defer'],wait_last32=curves[-1]['defer'],
                             split_first32=curves[-9]['split'],split_last32=curves[-1]['split']))
    save(a.output/'training.csv',logs)
    save(a.output/'curves.csv',curves)
    print('runs',len(logs),'steps',sum(r['steps'] for r in logs),
          'peak',max(r['peak_bytes'] for r in logs))


def live(a):
    details,events,all_scores = [],[],[]
    for seq in a.scenes:
        scene = '1_'+seq
        names = [(m,s,'full') for m in a.methods for s in ([0] if m in BASE else a.seeds)]
        names += [('geo',s,p) for p in a.policies for s in a.seeds]
        def directory(m,s,p):
            return a.source/f'{scene}_{m}_{s}_{p}'
        ref = directory('seed',0,'full')
        ref_meta = read(ref/'sealed.csv')[0]
        ref_scores = read(ref/'scores.csv')
        expected = [(r['index'],r['integrated']) for r in read(ref/'events.csv')]
        if len(expected)!=COUNTS[seq][0]:
            raise ValueError('missing expected writes')
        for m,s,p in names:
            folder = directory(m,s,p)
            meta = read(folder/'sealed.csv')[0]
            keys = dict(scene=scene,method=m,seed=s,policy=p)
            if meta['track_sha']!=ref_meta['track_sha'] or (
                    meta['scene'],meta['arm'],int(meta['seed']),meta['policy'])!=(scene,m,s,p):
                raise ValueError('mismatch in tracking or method')
            writes = read(folder/'events.csv')
            if [(r['index'],r['integrated']) for r in writes]!=expected:
                raise ValueError('tracking failure count changed')
            for e in writes:
                if int(e['split'])+int(e['accepted_splits'])>int(meta['budget']):
                    raise ValueError('shared split quota exceeded')
                if sum(int(e[k]) for k in ('keep','edited','drop','split'))!=int(e['sites']):
                    raise ValueError('action accounting')
                if sum(int(e[k]) for k in ('stale','checked','unseen'))!=int(e['pending']):
                    raise ValueError('review accounting')
                events.append(dict(**keys,**e))
            scores = read(folder/'scores.csv')
            if len(scores)!=2*COUNTS[seq][1] or not all(int(r['scored']) for r in scores):
                raise ValueError('missing reference must be reported separately')
            all_scores.extend(dict(**keys,**r) for r in scores)
            for mode in ('raw','bounded'):
                subset = lambda rs:[r for r in rs if r['readout']==mode]
                details.append(dict(**keys,readout=mode,points=int(meta['points']),
                    track_sha=meta['track_sha'],output_sha=meta['output_sha'],ids_sha=meta['ids_sha'],
                    planned=len(writes),accepted_frames=int(meta['writes']),
                    pending_tail=int(meta['pending_tail']),
                    **pool(subset(scores),subset(ref_scores)),
                    **{k:sum(int(e[k]) for e in writes) for k in ACTIONS}))
    save(a.output/'events.csv',events)
    save(a.output/'scores.csv',all_scores)
    average(details,a.output)


def frozen(a):
    details = []
    for seq in a.scenes:
        scores = read(a.source/seq/'scores.csv')
        by_arm = defaultdict(list)
        for r in scores:
            by_arm[r['arm'],r['readout']].append(r)
        if len(by_arm)!=74:
            raise ValueError('missing frozen test arm')
        for (name,renderer),rows in by_arm.items():
            base = by_arm['seed',renderer]
            if len(rows)!=COUNTS[seq][1] or any(
                    r['ids_sha']!=b['ids_sha'] or r['input_sha']!=b['input_sha']
                    for r,b in zip(rows,base,strict=True)):
                raise ValueError('unequal input or proposal set')
            first = rows[0]
            details.append(dict(scene=first['scene'],method=first['method'],
                               seed=int(first['seed']),policy=first['policy'],readout=renderer,
                               points=mean(int(r['points']) for r in rows),**pool(rows,base),
                               **{k:sum(int(r[k]) for r in rows)
                                  for k in ('keep','edited','drop','split','wait','camera')}))
        save(a.output/f'{seq}_scores.csv',scores)
    average(details,a.output)


def gains(a):
    all_rows,summary = [],[]
    for seq in a.scenes:
        records = read(a.source/seq/'forecast.csv')
        all_rows.extend(records)
        grouped = defaultdict(list)
        for r in records:
            grouped[r['method'],r['seed']].append(r)
        for (m,s),rows in grouped.items():
            if len(rows)!=COUNTS[seq][1]:
                raise ValueError('incomplete forecast grid')
            total = lambda k:sum(float(r[k]) for r in rows)
            summary.append(dict(scene=seq,method=m,seed=s,windows=len(rows),
                                witnesses=int(total('valid')),
                                sign_hits=int(total('camera_sign')),accepted=int(total('camera_taken')),
                                predicted=total('camera_hat')/len(rows),actual=total('camera_true')/len(rows),
                                mae=total('camera_error')/len(rows),
                                zero_mae=mean(abs(float(r['camera_true'])) for r in rows),
                                accepted_gain=total('camera_accepted_gain')/len(rows),
                                split_mae=total('split_residual_abs')/total('valid'),
                                value=total('committed_gain')/total('valid')))
    save(a.output/'forecast.csv',all_rows)
    save(a.output/'camera.csv',summary)


if __name__=='__main__':
    p = ArgumentParser(description=__doc__)
    p.add_argument('mode',choices=('fit','live','frozen','forecast'))
    p.add_argument('--source',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True)
    p.add_argument('--methods',nargs='*',default=[*BASE,'geo','plain','mlp'])
    p.add_argument('--policies',nargs='*',default=[])
    p.add_argument('--seeds',type=int,nargs='+',default=list(SEEDS))
    p.add_argument('--scenes',nargs='+',default=['desk','xyz'])
    a = p.parse_args()
    a.output.mkdir(exist_ok=True,parents=True)
    dict(fit=fits,live=live,frozen=frozen,forecast=gains)[a.mode](a)
