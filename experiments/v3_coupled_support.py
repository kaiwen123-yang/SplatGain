"""Factor D5 effects into geometry and coverage for the same C7 maps and poses."""
import argparse
from pathlib import Path

from experiments.v3_bench import pairs, poses, reference_transform, read, save, verify_track, role
from experiments.v3_map_seed import observation, arrays, SeedMap, setup, Tiled
from experiments.v3_map_projection import bounded_field
from experiments.v3_map_support import compare


def audit(a):
    setup()
    engine = Tiled(a.device)
    rows = []
    for scene in a.scenes:
        root = a.tum/('rgbd_dataset_freiburg'+scene)
        name = scene+'_C7'
        key = scene[2:] if scene in ['1_desk','1_xyz'] else scene
        post = a.coupled/name
        item, = read(post/'provenance.csv')
        final = post/'D5_k32.npz'
        if not final.exists():
            final = a.cache/(scene.removeprefix('1_')+'_C7')/'D5_k32.npz'
        raw = SeedMap.load(a.bench/name/'map.npz')
        refined = SeedMap.load(final)
        if (raw.fingerprint, refined.fingerprint) != (item['input_sha'], item['output_sha']):
            raise ValueError('different map identity')
        packets, _ = pairs(root)
        truth = poses(root, [t for t, _, _ in packets])
        trace = verify_track(packets, read(a.track/key/'C7/track.csv'))
        anchor, transform = reference_transform(packets, truth, trace)
        expected = {int(r['index']): r for r in read(post/'bounded/views.csv')}
        before = {int(r['index']): r for r in read(a.bounded/(name+'_bounded')/'views.csv')}
        for i, (t, _, line) in enumerate(packets):
            if role(i,40) != 'query':
                continue
            row = dict(scene=scene, index=i, anchor=anchor, status='missing_reference')
            if t in truth:
                q = observation(root, packets[i], transform @ truth[t])
                depths = [engine(bounded_field(arrays(m), q.K, q.pose, q.size), q.K, q.pose,
                                 q.size)[0][..., 5] for m in (raw, refined)]
                v = compare(*depths, q.depth.astype(float))
                if (int(expected[i]['ok2']) != v['after_ok2']+v['found_ok2'] or
                        int(before[i]['ok2']) != v['before_ok2']+v['lost_ok2'] or
                        int(expected[i]['valid']) != v['rays']):
                    raise ValueError(f'inconsistent support {scene} {i}')
                row.update(status='ok', **v)
            rows.append(row)
        print(scene, len(rows), flush=True)
        save(a.out, rows)


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    for flag in ('tum','bench','coupled','cache','bounded','track','out'):
        p.add_argument('--'+flag, type=Path, required=True)
    p.add_argument('--device', default='cuda')
    p.add_argument('scenes', nargs='+')
    audit(p.parse_args())
