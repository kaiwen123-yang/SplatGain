"""Arithmetic decomposition of the indoor change in threshold ranking.

The first four cells share the same covariance projection and contributors.
The last step compares the controlled cell to a different complete rasterizer.
This is a difference in readout of already frozen maps, not a training effect.
"""
import argparse
import csv
import math
from pathlib import Path
from experiments.v3e_paired import ARMS, save


def changes(fc, fp, sc, sp, external):
    # First -> accumulated under two definitions of depth, in both orders.
    combine = .5*((sc-fc)+(sp-fp))
    plane = .5*((fp-fc)+(sp-sc))
    other = external-sp
    if not math.isclose(fc+combine+plane+other, external, abs_tol=1.e-10):
        raise ValueError('unaccounted difference')
    return dict(first_center=fc, first_plane=fp, sum_center=sc, sum_plane=sp,
                aggregation_change=combine, intersection_change=plane,
                renderer_remainder=other, go_readout=external)


def decompose(records):
    plan = ('first_center', 'first_plane', 'sum_center', 'sum_plane', 'plane')
    for section in ('all', 'start', 'lap1', 'lap2', 'lap3', 'end'):
        rows = [v for v in records if v['section'] == section and v['rule'] in plan]
        keys = {(v['rule'], v['arm']): v for v in rows}
        if len(rows) != 2*len(plan) or set(keys) != {(k, a) for k in plan for a in ARMS}:
            raise ValueError('incomplete factorial cells')
        if len({(v['views'], v['valid']) for v in rows}) != 1:
            raise ValueError('different reference support')
        for field in ('ok2_pct', 'ok5_pct', 'ok10_pct', 'near_ok10_pct',
                      'middle_ok10_pct', 'far_ok10_pct'):
            if field.endswith('_ok10_pct'):
                band = field.split('_')[0]
                if len({v[band+'_valid'] for v in rows}) != 1:
                    raise ValueError('different distance band')
            gaps = [float(keys[k, 'sg'][field])-float(keys[k, 'go'][field]) for k in plan]
            yield dict(section=section, metric=field, **changes(*gaps))


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('geometry', type=Path)
    p.add_argument('--out', type=Path, required=True)
    args = p.parse_args()
    with args.geometry.open(encoding='utf8') as f:
        save(args.out, list(decompose(list(csv.DictReader(f)))))
