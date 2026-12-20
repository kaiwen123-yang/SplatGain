from argparse import ArgumentParser
from pathlib import Path

import json
from experiments.v3h_render import digest
from experiments.v3e_paired import save


def run(root,maps,config,approved,output):
    rows=[]
    for n in (1,2,3):
        private=maps/str(n)
        record=json.loads((private/'go.json').read_text())
        source=json.loads((root/'splits'/str(n)/'sealed.json').read_text())
        if (record['fold']!=n or any(record[t]!=source[t] for t in ['fold','inputs','poses','writes'])
            or digest(private/'GOFusion.ply')!=record['sha'] or digest(config/'equal/okvis2x_app_synchronous')!=record['app']
            or digest(config/'config/se2.yaml')!=record['config'] or
            digest(config/'config/optimization_params_tum_rgbd_gs.json')!=record['optimization'] or
            digest(root/'ship'/str(n)/'mav0/gt_trajectory.csv')!=record['csv']):
            raise ValueError('go model, sensor, config or pose mismatch')
        ref=json.loads((approved/str(n)/'go.json').read_text())
        if (ref['app']!=record['app'] or ref['writes']!=record['writes'] or ref['inputs']!=record['inputs']):
            raise ValueError('different GOFusion implementation or write set')
        rows.append(record)
    save(output,rows)


if __name__=='__main__':
    p=ArgumentParser(description='Check binary, configuration, transforms, timestamps and PLY after transfer.')
    for k in ('root','maps','config','approved','output'):p.add_argument(k,type=Path)
    run(**vars(p.parse_args()))
