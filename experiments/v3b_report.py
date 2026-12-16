"""Validate realized schedules, pose versions, delayed edits and consumer deadlines."""
from argparse import ArgumentParser
from collections import Counter
from pathlib import Path
from statistics import median
import csv
import numpy as np


def read(path):
    if not path.is_file():
        return []
    with path.open() as f:
        return list(csv.DictReader(f))


def save(path, rows):
    if rows:
        with path.open('x',newline='') as f:
            w=csv.DictWriter(f,fieldnames=list(dict.fromkeys(k for row in rows for k in row)),lineterminator='\n')
            w.writeheader()
            w.writerows(rows)


def total(rows,k):
    return sum(int(v.get(k) or 0) for v in rows)


def metrics(done, events, writes, frames):
    if len(frames)!=int(done['attempts']) or len(writes)!=int(done['scheduled']):
        raise ValueError('missing attempts')
    anchors = {int(r['index']):r for r in writes if r['integrated']=='1'}
    if len(anchors)!=int(done['integrations']):
        raise ValueError('missing writes')
    slots = {int(r['index']):r for r in frames}
    if len(slots)!=len(frames) or any(i%40==39 for i in slots):
        raise ValueError('invalid sensor trace')
    status = Counter(r['status'] for r in events)
    edit = [r for r in events if r['kind']=='edit']
    accepted = {int(r['index']):r for r in edit if r['status']=='accepted'}
    for frame in frames:
        if int(frame.get('prior_edit') or 0):
            prev=int(frame['prior_key'])
            if (prev not in accepted or int(accepted[prev]['epoch'])!=int(frame['prior_epoch'])
                    or prev>=int(frame['index'])):
                raise ValueError('invalid map feedback version')
    ready = [r for r in events if r['status']=='ready']
    drawn = [r for r in events if r['kind']=='render']
    changed = [r for r in ready if int(r['edit']) and int(accepted[int(r['index'])]['applied'])]
    for r in events:
        i=int(r['index'])
        if i not in anchors or int(r['epoch'])!=int(anchors[i]['epoch']):
            raise ValueError('unrecognized anchor version')
        if r['status']=='accepted' and float(r['end'])>float(r['expiry'])+.5:
            raise ValueError('late commit')
        if r['kind']=='render' and int(r['edit']) and i not in accepted:
            raise ValueError('uncommitted refined version')
    if total(writes,'revised') != int(done['revisions']):
        raise ValueError('incorrect revised anchor count')
    if ready and len(set((r['index'],r['edit']) for r in ready))!=len(ready):
        raise ValueError('repeated publication')
    if any(x['status'] not in ('ready','wrong_anchor','obsolete','superseded') for x in drawn):
        raise ValueError('unaccounted consumer state')
    if any(x['status'] not in ('accepted','wrong_anchor','obsolete','expired','busy','late_before_dispatch') for x in edit):
        raise ValueError('unaccounted edit')
    out = dict(decimated=sum(r['status']=='decimated' for r in frames),
               failed=sum(not r['T_wc'] and r['status']!='decimated' for r in frames),
               offers=len(edit),accepted=len(accepted),modified=sum(int(r['applied'])>0 for r in accepted.values()),
               actions=total(accepted.values(),'applied'),edit_expired=status['expired'],
               late_start=status['late_before_dispatch'],busy=status['busy'],
               edit_wrong_epoch=sum(r['status']=='wrong_anchor' for r in edit),
               edit_obsolete=sum(r['status']=='obsolete' for r in edit),
               peak_history=max(int(r['history']) for r in anchors.values()),
               feedback_after_commit=sum(int(r.get('prior_edit') or 0)>0 and int(r.get('map_rays') or 0)>0
                                         for r in frames),
               feedback_after_edit=sum(int(r.get('prior_edit') or 0)>0 and int(r.get('map_rays') or 0)>0
                                       and int(accepted[int(r['prior_key'])]['applied'])>0 for r in frames),
               draws=len(drawn),ready=len(ready),
               refined_ready=len(changed),ready_sources=len(set(r['index'] for r in ready)),
               rejected_epoch=sum(r['status']=='wrong_anchor' for r in drawn),
               replaced=status['superseded'],expired_render=sum(r['status']=='obsolete' for r in drawn))
    for k in ('pending','stale','checked','unseen','accepted','withdrawn','undone_splits','accepted_splits'):
        out['review_'+k] = total(writes,'delayed_'+k)
    if out['review_pending']!=out['review_stale']+out['review_checked']+out['review_unseen']:
        raise ValueError('pending decision count')
    process=[float(r['tracking_ms']) for r in frames if r['T_wc']]
    out.update(tracking_p50_ms=median(process),tracking_p95_ms=np.percentile(process,95))
    if ready:
        first={}
        for r in sorted(ready,key=lambda x:float(x['end'])):
            first.setdefault(int(r['index']),float(r['end'])-float(r['due']))
        times=list(first.values())
        out.update(host_p50_ms=median(times),host_p95_ms=np.percentile(times,95),host_p99_ms=np.percentile(times,99))
        if int(done['paced']):
            budget=float(done['budget'])
            timely=sum(v<=budget for v in times)
            out.update(timely=timely,timely_pct=timely/len(writes)*100,
                       timely_updated=sum(float(r['end'])-float(r['due'])<=budget for r in changed),
                       peak_backlog_ms=max(float(r['backlog_ms']) for r in frames))
    return out


def transplant_tables(root, tables, arms):
    """Require exactly the inputs, timestamps and denominators of the paired runs."""
    names=('maps','views','summary')
    outputs={'transplant_'+k:[] for k in names}
    used=set()
    def support(rows):
        return sorted((r['projection'],int(r['index']),r.get('valid','')) for r in rows)
    for run in sorted(tables['runs'],key=lambda r:(r['scene'],r['arm'])):
        scene,arm=run['scene'],run['arm']
        if arms and arm not in arms:
            continue
        used.add(arm)
        folder=root/scene/arm
        pieces={k:read(folder/(k+'.csv')) for k in names}
        for name,part in pieces.items():
            if not part or any((v['scene'],v['arm'])!=(scene,arm) for v in part):
                raise ValueError('missing transplant or inconsistent label')
            outputs['transplant_'+name].extend(part)
        meta,=pieces['maps']
        if meta['original']!=run['sha'] or (arm=='seed' and meta['transplanted']!=run['sha']):
            raise ValueError('unpaired map')
        if sorted(r['projection'] for r in pieces['summary'])!=['bounded','original']:
            raise ValueError('projection missing')
        if any(int(r['integrated'])!=int(run['integrations']) for r in pieces['summary']):
            raise ValueError('changed integration count')
        reference=[r for r in tables['queries'] if (r['scene'],r['arm'],r['clock'])==(scene,arm,'final')]
        if support(pieces['views'])!=support(reference):
            raise ValueError('unpaired transplant views')
    if arms and set(arms)!=used:
        raise ValueError('unknown transplant arm')
    return outputs


def run(a):
    tables = {k:[] for k in ('runs','motion','quality','queries','events','writes')}
    support={}
    for scene in a.scenes:
        for name in a.arms:
            path=a.source/scene/name
            row,=read(path/'done.csv')
            tag=dict(scene=scene,arm=name)
            frames=read(path/'track.csv')
            records=read(path/'events.csv')
            writes=read(path/'writes.csv')
            stats=metrics(row,records,writes,frames)
            tables['runs'].append({**tag,**row,**stats})
            for k,values in [('events',records),('writes',writes)]:
                tables[k].extend({**tag,**{j:v for j,v in r.items() if j!='revisions'}} for r in values)
            for k in ('motion','quality','queries'):
                part=read(path/'eval'/(k+'.csv'))
                if not part or any(v['scene']!=scene or v['arm']!=name for v in part):
                    raise ValueError('unverified '+str(path))
                tables[k].extend(part)
                if k=='queries':
                    for clock in ('final','available' if int(row['paced']) else 'prefix'):
                        for projection in ('original','bounded'):
                            points=sorted((r['index'], r['valid']) for r in part
                                          if r['clock']==clock and r['projection']==projection)
                            if support.setdefault(scene,points)!=points:
                                raise ValueError('changed reference support')
    if a.transplant_root:
        tables.update(transplant_tables(a.transplant_root,tables,a.transplant_arms))
    a.out.mkdir(parents=True,exist_ok=False)
    for k,v in tables.items():
        save(a.out/(k+'.csv'),v)
        print(k,len(v))


if __name__=='__main__':
    p=ArgumentParser(description=__doc__)
    p.add_argument('--source',type=Path,default=Path('work/system'))
    p.add_argument('--scenes',nargs='+',required=True)
    p.add_argument('--arms',nargs='+',required=True)
    p.add_argument('--out',type=Path,required=True)
    p.add_argument('--transplant-root',type=Path)
    p.add_argument('--transplant-arms',nargs='+')
    args=p.parse_args()
    if args.transplant_arms and not args.transplant_root:
        p.error('need --transplant-root')
    run(args)
