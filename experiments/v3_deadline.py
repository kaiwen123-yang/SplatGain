"""Distinguish latest complete output from a fresh output at each requested time."""
import argparse
import csv
from pathlib import Path
import numpy as np


def read(path):
    with path.open() as stream:
        return list(csv.DictReader(stream))


def save(path, rows):
    with path.open('x', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator='\n')
        w.writeheader()
        w.writerows(rows)


def account(summary, jobs, scores):
    budget = float(summary['budget_ms'])
    delivered = {int(e['index']): e for e in jobs if e['status']=='delivered'}
    if len(delivered) != int(summary['rendered']):
        raise ValueError('incomplete render trace')
    fresh = []
    audited = []
    for r in scores:
        if r['status'] != 'ok':
            raise ValueError('need fixed reference support, including no-output requests')
        j = delivered[int(r['source'])]
        elapsed = float(j['available_ms'])-float(j['due_ms'])
        age = float(r['age_ms'])
        if abs(age-elapsed-float(r['ready_margin_ms'])) > .001 or age < elapsed-.001:
            raise ValueError('clock inconsistent')
        ok = elapsed <= budget
        eligible = ok and age <= budget
        if eligible:
            fresh.append(r)
        audited.append(dict(index=r['index'], source=r['source'], refined=r['refined'], age_ms=age,
                            source_ms=elapsed, met_source_budget=int(ok), fresh=int(eligible)))
    def total(group, k):
        return sum(float(r[k]) for r in group)
    valid = total(scores, 'valid')
    late = valid-total(fresh, 'valid')
    ages = [v['age_ms'] for v in audited]
    on_time = sum(float(v['available_ms'])-float(v['due_ms']) <= budget for v in delivered.values())
    if on_time != int(summary['on_time']) or len(scores) != int(summary['queries']):
        raise ValueError('inconsistent totals')
    return audited, dict(scheduled=summary['scheduled'], requested=summary['requested'],
                         delivered=len(delivered), on_time=on_time, budget_ms=budget,
                         on_time_pct=100*on_time/int(summary['scheduled']),
                         latest_queries=len(scores), latest_refined=int(total(scores, 'refined')),
                         latest_source_late=len(scores)-int(total(audited, 'met_source_budget')),
                         latest_median_age_ms=np.median(ages), latest_max_age_ms=max(ages),
                         fresh_queries=len(fresh), valid_rays=int(valid), expired_rays=int(late),
                         fresh_ok2_pct=100*total(fresh, 'ok2')/valid,
                         fresh_ok5_pct=100*total(fresh, 'ok5')/valid,
                         fresh_ok10_pct=100*total(fresh, 'ok10')/valid,
                         fresh_miss_pct=100*(total(fresh, 'miss')+late)/valid,
                         fresh_l1_miss1m_cm=100*(total(fresh,'l1_sum_m')+total(fresh,'miss')+late)/valid)


def run(base, output):
    output.mkdir(parents=True, exist_ok=False)
    details, summaries = [], []
    for mode in ['delivery', 'live/queue', 'live/drop']:
        folder = base/mode
        jobs = read(folder/'jobs.csv')
        scores = read(folder/'queries.csv')
        for s in read(folder/'summary.csv'):
            key = dict(mode=mode, scene=s['scene'], branch=s['branch'])
            def subset(data):
                return [r for r in data if (r['scene'], r['branch']) == (s['scene'], s['branch'])]
            checks, stats = account(s, subset(jobs), subset(scores))
            details.extend({**key, **row} for row in checks)
            summaries.append({**key, **stats})
    save(output/'queries.csv', details)
    save(output/'summary.csv', summaries)


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--base', type=Path, default=Path('results/v3'))
    p.add_argument('--output', type=Path, required=True)
    a = p.parse_args()
    run(a.base, a.output)
