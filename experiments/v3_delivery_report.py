"""Reconcile consumer availability with query times and compare paired support."""
import argparse
from pathlib import Path
import numpy as np

from experiments.v3_bench import save, read
from splatgain.v3.metrics import pool, timing
from splatgain.v3.tum import pairs, role


def collect(root, base, out):
    all_rows, jobs, scores, timeline, sensors = [], [], [], [], []
    for scene in ['desk', 'xyz']:
        packets, _ = pairs(root/('rgbd_dataset_freiburg1_'+scene))
        queries = [i for i in range(len(packets)) if role(i, 40) == 'query']
        def clock(i):
            return (packets[i][0]-packets[0][0])*1000
        for branch in ('base', 'geo6', 'geo2'):
            folder = base/(scene+'_'+branch)
            summary, = read(folder/'summary.csv')
            events = read(folder/'jobs.csv')
            results = read(folder/'queries.csv')
            writes = read(folder/'writes.csv')
            draws = [r for r in events if r['status'] == 'delivered']
            if len(draws) != int(summary['rendered']) or int(summary['scheduled']) != len(writes):
                raise ValueError('incomplete ledger')
            if sum(float(r['available_ms'])-float(r['due_ms']) <= float(summary['budget_ms'])
                   for r in draws) != int(summary['on_time']):
                raise ValueError('deadline mismatch')
            if [int(r['index']) for r in results] != queries:
                raise ValueError('query support changed')
            for i, row in zip(queries, results):
                valid = [r for r in draws if float(r['available_ms']) <= clock(i)]
                if not valid or row['status'] != 'ok':
                    raise ValueError('incomplete delivery, cannot compare as full support')
                if int(valid[-1]['index']) != int(row['source']) or valid[-1]['refined'] != row['refined']:
                    raise ValueError('future or obsolete readout')
            for k, v in pool(results).items():
                if v != '' and not np.isclose(float(summary[k]), v):
                    raise ValueError(k)
            tag = dict(scene=scene, branch=branch)
            if (folder/'sensor.csv').exists():
                trace = read(folder/'sensor.csv')
                if [int(r['index']) for r in trace] != [i for i in range(len(packets)) if role(i,40)=='sensor']:
                    raise ValueError('lost sensor rows')
                dropped = sum(r['status']=='backlog_drop' for r in trace)
                accepted = sum(int(r['accepted']) for r in trace)
                if accepted != int(summary['sensor_accepted']):
                    raise ValueError('tracking ledger')
                if 'pose_max_abs' in summary and float(summary['pose_max_abs']) != 0.:
                    raise ValueError('live and stored tracking differ')
                summary.update(sensor_dropped=dropped, tracking_failed=len(trace)-dropped-accepted,
                               accepted_fps=1000*accepted/float(summary['wall_ms']))
                distinguish_latency(summary, trace)
                sensors.extend({**tag, **r} for r in trace)
            summary.update(last_ms=float(draws[-1]['available_ms'])-float(draws[-1]['due_ms']),
                           last_lag_pairs=int(writes[-1]['index'])-int(draws[-1]['index']))
            all_rows.append({**summary, **tag})
            for target, data in [(jobs, events), (scores, results), (timeline, writes)]:
                target.extend({**tag, **r} for r in data)
    for suffix, data in [('summary', all_rows), ('jobs', jobs), ('queries', scores), ('writes', timeline)]:
        save(out/(suffix+'.csv'), data)
    if sensors:
        save(out/'sensors.csv', sensors)


def distinguish_latency(summary, trace):
    """All dispositions include backpressure drops. Accepted poses are a subset."""
    for tag, rows in [('handling', trace), ('tracked', [r for r in trace if int(r['accepted'])])]:
        metrics = timing([float(r['latency_ms']) for r in rows]) if rows else {}
        for k in ('p50_ms', 'p95_ms', 'p99_ms'):
            summary.pop('track_'+k, None)
            summary[tag+'_'+k] = metrics.get(k, '')


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    for param in ['root', 'source', 'output']:
        p.add_argument('--'+param, type=Path, required=True)
    a = p.parse_args()
    collect(a.root, a.source, a.output)
