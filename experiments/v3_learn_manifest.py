"""Publish only counts, frame indices and digests for verified sensor-only caches."""
from argparse import ArgumentParser
from hashlib import sha256
from pathlib import Path

import torch

from experiments.s9_report import save
from experiments.v3_learn_train import checked, files, teacher_path
from splatgain.v3_learn_data import TRAIN, prefix_hash
from splatgain.v3.tum import role


def inspect(args):
    rows = []
    for scene in args.scenes:
        source = args.track_root/f'{scene}_40'/'track.csv'
        digest = prefix_hash(source)
        all_paths = sorted((args.cache/scene).glob('*.pt'))
        selection = set(files(args,scene))
        for path in all_paths:
            record = checked(path)
            if record['source']!=digest:
                raise ValueError('source trajectory changed')
            old,current,later = record['indices']
            if any(role(t,40)=='query' for t in (old,current,later)):
                raise ValueError('forbidden query')
            x = record['sensor']
            if len(x['ids'].unique())!=len(x['p']):
                raise ValueError('repeated editable identity')
            row = dict(scene=scene,track_sha256=digest,old=old,current=current,later=later,
                       selected=int(path in selection),sites=len(x['ids']),
                       selection_sha256=sha256(x['ids'].numpy().tobytes()).hexdigest(),
                       birth=int(x['meta'][:,0].sum()),measured=int((x['meta'][:,2]>0).sum()),
                       current_valid=int((x['cur']['obs'][...,3]>0).sum()),
                       current_inside=int(x['cur']['inside'].sum()),
                       future_inside=int(record['supervision']['inside'].sum()),
                       teacher_steps='',teacher_delta_rms='',teacher_m_rms='',teacher_v_rms='')
            if path in selection:
                teacher = torch.load(teacher_path(args,path),weights_only=True,map_location='cpu')
                if (teacher['source']!=digest or teacher['indices']!=record['indices']
                        or not all(torch.isfinite(v).all() for v in teacher['adam'].values())):
                    raise ValueError('teacher failed validation')
                rms = {k:float(v.square().mean().sqrt()) for k,v in teacher['adam'].items()}
                row.update(teacher_steps=args.adam_steps,teacher_delta_rms=rms['x'],
                           teacher_m_rms=rms['m'],teacher_v_rms=rms['v'])
            rows.append(row)
        print(scene,len(all_paths),len(selection),flush=True)
    save(args.output,rows)


if __name__=='__main__':
    p = ArgumentParser(description=__doc__)
    p.add_argument('--cache',type=Path,required=True)
    p.add_argument('--track-root',type=Path,required=True)
    p.add_argument('--scenes',nargs='+',choices=TRAIN,required=True)
    p.add_argument('--samples',type=int,default=96)
    p.add_argument('--adam-steps',type=int,default=8)
    p.add_argument('--route',choices=('full','no_history'),default='full')
    p.add_argument('--output',type=Path,required=True)
    a = p.parse_args()
    torch.set_num_threads(1)
    inspect(a)
