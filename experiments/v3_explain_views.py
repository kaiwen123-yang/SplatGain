"""Re-render the earlier middle valid query per sequence and verify the published counts."""
from argparse import ArgumentParser
from pathlib import Path
import numpy as np
from experiments.v3_bench import (pairs, poses, read, save, verify_track,
                                  reference_transform, observation, setup, Tiled)
from experiments.v3_map_seed import SeedMap, arrays
from experiments.v3_map_projection import bounded_field
from splatgain.v3.metrics import image_scores


def render(a):
    setup()
    old = read(a.results/'bench/bounded_queries.csv')
    new = read(a.results/'coupled/queries.csv')
    engine = Tiled(a.device)
    receipts = []
    a.out.mkdir(parents=True, exist_ok=False)
    for s in read(a.results/'bench/inputs.csv'):
        scene = s['scene']
        key = scene[2:] if scene in ('1_desk', '1_xyz') else scene
        name = 'rgbd_dataset_freiburg'+scene
        def queries(rows, arm):
            return {int(r['index']): r for r in rows if r['sequence']==name and
                    r['arm']==arm and r['status']=='ok'}
        before, after = queries(old, 'C7_bounded'), queries(new, 'C7_D5')
        if not before or before.keys() != after.keys():
            raise ValueError('unpaired maps')
        i = sorted(before)[(len(before)-1)//2]
        root = a.tum/name
        seq, _ = pairs(root)
        truth = poses(root, [t for t, _, _ in seq])
        trace = verify_track(seq, read(a.work/'track'/key/'C7/track.csv'))
        anchor, T = reference_transform(seq, truth, trace)
        q = observation(root, seq[i], T @ truth[seq[i][0]])
        base = a.work/'bench'/(scene+'_C7')/'map.npz'
        trial = a.work/'coupled'/(scene+'_C7')
        ledger, = read(trial/'provenance.csv')
        end = trial/'D5_k32.npz'
        if not end.exists():
            end = a.work/'opt'/(scene.removeprefix('1_')+'_C7')/'D5_k32.npz'
        data = dict(rgb=np.rint(255*q.rgb).astype('uint8'), valid=q.depth>0)
        for tag, model_path, expected, digest in [
                ('before', base, before[i], ledger['input_sha']),
                ('after', end, after[i], ledger['output_sha'])]:
            m = SeedMap.load(model_path)
            if m.fingerprint != digest:
                raise ValueError('different frozen map')
            effective = bounded_field(arrays(m), q.K, q.pose, q.size)
            im = engine(effective, q.K, q.pose, q.size)[0]
            z = im[..., 5]
            score = image_scores(z, im[..., :3], q)
            counts = {k:score[k] for k in ('valid','hit','near','far','miss','ok2','ok5','ok10')}
            if (any(v != int(expected[k]) for k,v in counts.items()) or
                    abs(score['l1_sum_m']-float(expected['l1_sum_m'])) > 1e-4 or
                    abs(score['sse']-float(expected['sse'])) > .1):
                raise ValueError(f'cannot reproduce {scene} {i} {tag}')
            mask = np.full(z.shape, 0, dtype=np.uint8)
            valid = q.depth>0
            hit = valid & np.isfinite(z) & (z>0)
            err = z-q.depth.astype(float)
            mask[valid] = 1
            mask[hit] = 2
            mask[hit & (err < -.10)] = 3
            mask[hit & (err > .10)] = 4
            if any(int((mask==j).sum()) != counts[k] for j,k in [(1,'miss'),(2,'ok10'),(3,'near'),(4,'far')]):
                raise ArithmeticError('wrong overlay counts')
            data[tag] = np.rint(255*np.clip(im[..., :3], 0, 1)).astype('uint8')
            data[tag+'_mask'] = mask
            receipts.append(dict(scene=scene, index=i, anchor=anchor, variant=tag, points=len(m.counts),
                                 **counts, l1_cm=100*score['l1_sum_m']/score['hit']))
        np.savez_compressed(a.out/(scene+'.npz'), **data)
        print(scene, i, 'verified', flush=True)
    save(a.out/'views.csv', receipts)


if __name__=='__main__':
    p = ArgumentParser(description=__doc__)
    p.add_argument('--tum', type=Path, required=True)
    p.add_argument('--work', type=Path, default=Path('work'))
    p.add_argument('--results', type=Path, default=Path('results/v3'))
    p.add_argument('--out', type=Path, required=True)
    p.add_argument('--device', choices=['cpu','cuda'], default='cpu')
    render(p.parse_args())
