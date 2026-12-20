"""Stream v3d numerical trajectories and scoring references, without images."""
import csv
import json
from pathlib import Path
import sys

import numpy as np
from splatgain.v3.tum import poses


def read(path):
    with path.open() as f:
        return list(csv.DictReader(f))


def export(root):
    series = {}
    for folder in sorted((root/'auto7/work/formal').glob('*/sg')):
        scene = folder.parent.name
        issued, final = [read(folder/f'{tag}.csv') for tag in ['issued', 'corrected']]
        if not (folder/'done.json').is_file():
            raise ValueError('unfinished run')
        clocks = read(root/'auto7/work/eval'/scene/'clocks.csv')
        common = {int(r['index']) for r in clocks if r['arm']=='sg' and int(r['common'])}
        ids = np.array([int(r['index']) for r in issued])
        if not np.array_equal(ids, [i for i in range(ids[-1]+1) if i%40 != 39]):
            raise ValueError('sensor sequence changed')
        stamp = np.array([int(r['ns']) for r in issued])
        times = [json.loads(s)['timestamp'] for s in
                 (root/'auto7/work/sensors'/scene/'sensor.jsonl').read_text().splitlines()]
        for rows in (issued, final):
            if not np.array_equal(ids, [int(r['index']) for r in rows]):
                raise ValueError('index mismatch')
            if not np.array_equal(stamp, [int(r['ns']) for r in rows]):
                raise ValueError('time mismatch')
        if not np.array_equal(stamp, [round(t*1e9) for t in times]):
            raise ValueError('manifest mismatch')
        lookup = poses(root/'data/tum'/('rgbd_dataset_freiburg'+scene), times)
        valid = np.isin(ids, list(common))
        gt = np.stack([lookup[t] for t, ok in zip(times, valid) if ok])
        series.update({scene+'_'+k:v for k,v in dict(
            ids=ids, ns=stamp, mask=valid, truth=gt,
            issued=np.array([json.loads(r['T_wc']) for r in issued]),
            final=np.array([json.loads(r['T_wc']) for r in final])).items()})
    if len(series) != 7*6:
        raise ValueError('expected seven sealed scenes')
    np.savez_compressed(sys.stdout.buffer, **series)


if __name__ == '__main__':
    export(Path(sys.argv[1]))
