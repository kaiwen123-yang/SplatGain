"""Complete the C0/C2/C7 x SeedMap/D5 comparison on sealed seven-scene traces.

Run one arm per process. Reuse a window only if its input and output field
fingerprints match the D0 control and the original optimizer ledger.
"""
import argparse
from pathlib import Path
from types import SimpleNamespace
import torch

from experiments.v3_bench import evaluate, read, save, setup, pairs
from experiments.v3_map_transfer import frames
from experiments.v3_map_fit import refit, schedule, Keyframes, SeedMap


def run(a):
    setup()
    torch.cuda.set_per_process_memory_fraction(.115)
    model = SeedMap.load(a.control)
    prefix = model.fingerprint
    a.out.mkdir(exist_ok=True, parents=True)
    folder = a.cache or a.out
    checkpoint = folder/'D5_k32.npz'
    if not checkpoint.exists() and not a.cache:
        sensors, _ = pairs(a.root)
        views = [f for i, f in frames(a.root, sensors, a.track) if f is not None]
        if not views or views[-1].time != model.last_time or model.frames != len(views):
            raise ValueError('trajectory and sensor writes differ')
        refit(model, Keyframes.from_frames(views), schedule(views,32), 5, [32], folder, 'D5')
        del views
        torch.cuda.empty_cache()
    item, = [r for r in read(folder/'D5_steps.csv') if r['step']=='32']
    if item['input_sha'] != prefix or item['output_sha'] != SeedMap.load(checkpoint).fingerprint:
        raise ValueError('inconsistent prefix or checkpoint')
    save(a.out/'provenance.csv', [dict(scene=a.root.name, tracking=a.arm,
                                      points=len(model.counts), writes=model.frames, **item)])
    if not (a.out/'bounded/summary.csv').exists():
        evaluate(SimpleNamespace(root=a.root, track=a.track, out=a.out/'bounded',
                                 arm=a.arm+'_D5', snapshot=checkpoint, calibrated=False,
                                 direct=None, bounded=True, width=1., no_lpips=False, device='cuda'))


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('root', type=Path)
    p.add_argument('--control', type=Path, required=True)
    p.add_argument('--track', type=Path)
    p.add_argument('--arm', choices=('C0','C2','C7','supplied'), required=True)
    p.add_argument('--cache', type=Path)
    p.add_argument('--out', required=True, type=Path)
    args = p.parse_args()
    if (args.arm=='supplied') != (args.track is None):
        p.error('track required for autonomous runs only')
    run(args)
