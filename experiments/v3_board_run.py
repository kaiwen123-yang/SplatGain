"""Read-only NX monitor for a bounded-by-work mapping or inference command.

No power-mode change or clock overrides. Consumption is the observed module
input over the sampled interval, not energy of the whole robot or sensor.
"""
import argparse
import csv
import json
import re
import shutil
import subprocess
import sys
from pathlib import Path
from time import monotonic, sleep

from experiments.s2_board import collect, read


def rail(folder):
    candidates = []
    for p in sorted(folder.glob('hwmon*/in*_label')):
        if (read(p) or '').strip().upper() != 'VDD_IN':
            continue
        match = re.fullmatch(r'in(\d+)_label', p.name)
        if match:
            ch = match[1]
            v, i = p.with_name('in'+ch+'_input'), p.with_name('curr'+ch+'_input')
            if v.is_file() and i.is_file():
                candidates.append((v, i))
    return candidates[0] if len(candidates) == 1 else None


def sample(sensor, start, temps, system=Path('/proc/meminfo')):
    now = monotonic()-start
    fields = dict(t=now, power_w='', free_kib='', hottest_c='')
    if sensor:
        try:
            mv, ma = [float(read(p)) for p in sensor]
            if mv > 0 and ma >= 0:
                fields['power_w'] = mv*ma*1e-6
        except (ValueError, TypeError):
            pass
    free = re.search(r'MemAvailable:\s+(\d+)', read(system) or '')
    if free:
        fields['free_kib'] = int(free[1])
    readings = [float(v)/1000 for v in (read(p) for p in temps) if v and v.lstrip('-').isdigit()]
    if readings:
        fields['hottest_c'] = max(readings)
    return fields


def summarize(rows, interval):
    pairs = list(zip(rows, rows[1:]))
    valid = [(a, b) for a, b in pairs if a['power_w'] != '' and b['power_w'] != ''
             and 0 < b['t']-a['t'] <= 3*interval]
    covered = sum(b['t']-a['t'] for a, b in valid)
    energy = sum((b['t']-a['t'])*(a['power_w']+b['power_w'])/2 for a, b in valid)
    return dict(samples=len(rows), valid_pairs=len(valid), elapsed_s=rows[-1]['t']-rows[0]['t'],
                measured_s=covered, observed_j=energy if valid else None,
                complete_j=energy if valid and len(valid)==len(pairs) else None)


def main(a):
    board = collect()
    board.update(l4t=read('/etc/nv_tegra_release'), trtexec=bool(shutil.which('trtexec') or
                 Path('/usr/src/tensorrt/bin/trtexec').is_file()))
    sensor = rail(Path('/sys/class/hwmon')) if board['is_orin_nx'] else None
    board['module_input'] = bool(sensor)
    a.output.mkdir(parents=True, exist_ok=False)
    (a.output/'board.json').write_text(json.dumps(board, indent=2)+'\n')
    if not board['is_orin_nx'] and not a.host_test:
        print('No verified NX. No benchmark started.')
        return 2
    if not a.program:
        print('Inventory only.')
        return 0
    interval = a.interval_ms/1000
    temps = sorted(Path('/sys/class/thermal').glob('thermal_zone*/temp')) if board['is_orin_nx'] else []
    rows = []
    cmd = a.program[1:] if a.program[0]=='--' else a.program
    if not cmd:
        raise ValueError('empty command')
    with (a.output/'program.log').open('xb') as out, (a.output/'samples.csv').open('x', newline='') as stream:
        start = monotonic()
        job = subprocess.Popen(cmd, stdout=out, stderr=subprocess.STDOUT)
        while True:
            rows.append(sample(sensor, start, temps))
            if len(rows) == 1:
                writer = csv.DictWriter(stream, fieldnames=rows[0], lineterminator='\n')
                writer.writeheader()
            writer.writerow(rows[-1])
            stream.flush()
            if job.poll() is not None:
                break
            sleep(interval)
    result = dict(exit_code=job.returncode, nx=board['is_orin_nx'], **summarize(rows, interval))
    (a.output/'envelope.json').write_text(json.dumps(result, indent=2)+'\n')
    return job.returncode


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--interval-ms', type=int, default=200)
    p.add_argument('--host-test', action='store_true')
    p.add_argument('program', nargs=argparse.REMAINDER)
    args = p.parse_args()
    if args.interval_ms <= 0:
        p.error('positive sampling interval required')
    sys.exit(main(args))
