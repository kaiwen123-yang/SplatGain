"""Assemble a portable, network-free reader from the committed numeric tables."""
import csv
import json
from pathlib import Path
from argparse import ArgumentParser

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT/'results/v3'


def read(name):
    with (DATA/(name+'.csv')).open(encoding='utf8') as f:
        return list(csv.DictReader(f))


def build(path):
    charts = dict(motion=read('track/seven/macro'), main=read('system/macro'),
                  mixed=read('learn/mixed/mean'), clocks=read('deadline/summary'),
                  comparison=read('system/common_hits'), joint=read('system/joint'),
                  sources=read('bench/inputs'), raw=read('bench/mapping'),
                  bounded=read('bench/bounded_mapping')+read('coupled/mapping'),
                  replica=read('replica/summary'))
    external = []
    for suffix in ['', '/1_xyz', '/1_desk2', '/1_room']:
        external.extend(r for r in read('external'+suffix+'/mapping') if r['post']=='1')
    for key in ('supplied','c0'):
        for r in read('external/splatam/'+key+'/summary'):
            external.append(dict(r, sequence='rgbd_dataset_freiburg1_desk', method='SplaTAM',
                                 poses='tracked' if key=='c0' else 'supplied', integrated=r['input_frames']))
    charts['external'] = external
    text = (ROOT/'experiments/v3_dashboard.html').read_text(encoding='utf8')
    payload = json.dumps(charts, ensure_ascii=False, separators=(',', ':'), allow_nan=False)
    path.parent.mkdir(exist_ok=True, parents=True)
    path.write_text(text.replace('/*DATA*/',payload.replace('<',r'\u003c')), encoding='utf8', newline='\n')


if __name__ == '__main__':
    p = ArgumentParser(description=__doc__)
    p.add_argument('--output', type=Path, required=True)
    build(p.parse_args().output)
