"""Validate a sealed indoor run and emit aggregate costs without private poses."""
import argparse
import csv
import json
from pathlib import Path
import re
import subprocess

import numpy as np

from experiments.v3e_paired import check_events, save


def read(path):
    with path.open() as f:
        return list(csv.DictReader(f))


def elapsed(path):
    # Linux stat with subsecond timestamps. Keep both clocks on WSL.
    dates = subprocess.check_output(['stat', '-c', '%w|%y', path], text=True).strip().split('|')
    if '-' in dates:
        raise ValueError('file creation timestamp unavailable')
    start, end = [float(subprocess.check_output(['date', '-d', d, '+%s.%N'])) for d in dates]
    if end <= start:
        raise ValueError('invalid monitor interval')
    return end-start


def audit(root):
    inputs = read(root/'receipts.csv')
    writes = read(root/'fusion.csv')
    held = [int(v) for v in (root/'held_rgb_ns.txt').read_text().splitlines()]
    if len(held) != 1275 or len(set(held)) != len(held):
        raise ValueError('expected 1275 distinct queries')
    if [int(r['k']) for r in inputs] != [i for i in range(10204) if i % 8 in (0, 3, 6)]:
        raise ValueError('changed mapping set')
    counts = np.load(root/'depthcount.npy', allow_pickle=False)
    if ([r['k'] for r in inputs] != [r['k'] for r in writes]
            or [int(r['valid']) for r in inputs] != counts.tolist()):
        raise ValueError('inconsistent full-resolution depth support')
    log = (root/'goRun/run.log').read_text(errors='replace')
    if any(msg in log for msg in ('SG8 DROP', 'GS integration failed', 'GS finalization reported failure')):
        raise ValueError('integration failure or dropped packet')

    def events(tag):
        return [(int(i), int(j)) for i, j in re.findall('SG8 '+tag+r' (\d+) (\d+)', log)]

    n = check_events([int(v['rgb_ns']) for v in inputs], events('RETURN'), events('COUNT'),
                     [int(v['stamp']) for v in writes], held)
    result, = read(next((root/'goRun').glob('*run_summary.csv')))
    if n != int(result['save_iteration_frames']):
        raise ValueError('wrong final integration count')
    for arm, path, points, dim in (
            ('sg', 'D5.ply', int(writes[-1]['points']), 17),
            ('go', 'C.ply', int(result['final_global_gaussian_count']), 62)):
        work = root/(arm+'Run')
        info = json.loads((work/'wall.json').read_text())
        if info['return_code'] or not points:
            raise ValueError('failed program')
        data = root/path
        with data.open('rb') as f:
            if f.readline().strip() != b'ply' or f.readline().strip() != b'format binary_little_endian 1.0':
                raise ValueError('unexpected PLY')
            fields = []
            for line in f:
                if line.strip() == b'end_header':
                    break
                fields.append(line.strip())
            else:
                raise ValueError('truncated header')
            if (f'element vertex {points}'.encode() not in fields
                    or sum(line.startswith(b'property float ') for line in fields) != dim
                    or data.stat().st_size != f.tell()+points*4*dim):
                raise ValueError('invalid map size')
        resource = work/'resources.csv'
        samples = read(resource)
        if len(samples) < 2 or abs(float(samples[-1]['wall_sec'])-info['elapsed_s']) > 2:
            raise ValueError('incomplete samples')
        if abs(max(float(v['gpu_board_MiB']) for v in samples)-info['idle_gpu_mib']
               -info['gpu_delta_mib']) > .02:
            raise ValueError('inconsistent peak')
        wall = elapsed(resource)
        yield dict(arm=arm, integrations=n, points=points, wall_interval_s=wall,
                   monotonic_s=info['elapsed_s'], program_reported_s=result['total_processing_time_sec']
                   if arm == 'go' else '', cpu_s=info['cpu_s'], gpu_delta_mib=info['gpu_delta_mib'],
                   rss_mib=info['rss_peak_mib'], ply_mib=data.stat().st_size/2**20)


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root', type=Path, required=True)
    p.add_argument('--out', type=Path, required=True)
    args = p.parse_args()
    save(args.out, list(audit(args.root)))
