"""Single-pass, alternating full-system runs with isolated manifests and exclusive GPU use."""
from argparse import ArgumentParser
import csv
from pathlib import Path
import json
import os
import re
import sys
import time
import subprocess
from experiments.v3d_input import records
from experiments.v3c_duel import Watch,file_hash,APP,REV

ORDER=('1_desk','1_xyz','1_desk2','1_room','2_xyz','2_desk','3_long_office_household')


def command(root,out,arm):
    root,out=root.resolve(),out.resolve()
    here=Path(__file__).resolve().parent
    if arm=='sg':
        return [sys.executable,'-Bu',str(here/'v3d_sg.py'),'--root',str(root),'--out',str(out)]
    if arm not in ('copy','sparse','stereo'):
        raise ValueError('unknown frontend')
    return [sys.executable,'-Bu',str(here/'v3d_input.py'),arm,'--root',str(root),'--out',str(out)]


def run(a,scene,arm):
    root=a.sensors/scene
    manifest=root/'sensor.jsonl'
    out=a.out/scene/arm
    if (out/'done.json').is_file():
        old=json.loads((out/'done.json').read_text())
        if old['manifest']!=file_hash(manifest) or old['arm']!=arm or old['scene']!=scene:
            raise ValueError('stale run')
        print(scene,arm,'sealed',flush=True)
        return
    if out.exists():
        out.rename(out.with_name(arm+'.incomplete-'+str(time.time_ns())))
    out.mkdir(parents=True)
    packets=list(records(root))
    if sorted(p.name for p in root.iterdir())!=['depth','rgb','sensor.jsonl']:
        raise ValueError('unexpected input')
    cmd=command(root,out,arm)
    w=Watch()
    with (out/'run.log').open('xb') as log:
        w.run(cmd,cwd=out,stdout=log,stderr=subprocess.STDOUT,check=True,env=os.environ.copy())
    stats=dict(scene=scene,arm=arm,manifest=file_hash(manifest),attempts=len(packets),
               scheduled=sum(int(r['id'])%8==0 for r in packets),**w.measured)
    if arm=='sg':
        stats.update(json.loads((out/'system.json').read_text()))
        model=out/'map.npz'
    else:
        log=(out/'run.log').read_text(errors='replace')
        if f'adapter {arm} baseline ' not in log:
            raise ValueError('unregistered camera adapter')
        if ('GT pose mapping:' in log or (out/'mav0/gt_trajectory.csv').exists()
                or 'GS integration failed' in log or 'GS finalization reported failure' in log):
            raise ValueError('unexpected trajectory or invalid integration')
        summary,=out.glob('*run_summary.csv')
        with summary.open() as stream:
            r,=csv.DictReader(stream)
        model,=(out/'gs/merged').glob('iteration_*/point_cloud.ply')
        with (out/'okvis2-slam_trajectory.csv').open() as f:
            issued=list(csv.reader(f))[1:]
        integrated=int(r['save_iteration_frames'])
        if integrated<1 or int(r['final_global_gaussian_count'])<1:
            raise ValueError('no map')
        stats.update(source=REV,binary=file_hash(Path(os.environ['GO'])/'equal'/APP),
                     prep_s=float(re.search(r'frontend preparation ([0-9.]+)',log)[1]),
                     integrated=integrated,points=int(r['final_global_gaussian_count']),
                     poses=len({v[0] for v in issued}),keyframes=int(r['keyframes']),
                     warnings=log.count('tracking lost'),drops=log.count('SG8 DROP'),
                     internal_s=float(r['total_processing_time_sec']),refine_s=float(r['global_opt_time_sec']))
    stats.update(sha=file_hash(model),fps=len(packets)/w.measured['elapsed_s'],
                 map_mib=model.stat().st_size/2**20)
    (out/'done.json').write_text(json.dumps(stats)+'\n')
    print(scene,arm,stats['attempts'],stats['poses'],stats['integrated'],stats['points'],
          round(stats['elapsed_s'],3),stats['gpu_mib'],flush=True)


if __name__=='__main__':
    p=ArgumentParser(description=__doc__)
    p.add_argument('--sensors',type=Path,default=Path('work/sensors'))
    p.add_argument('--out',type=Path,default=Path('work/formal'))
    p.add_argument('--scenes',nargs='+',default=ORDER,choices=ORDER)
    p.add_argument('--arms',nargs='+',choices=['sg','stereo','copy','sparse'])
    p.add_argument('--wait-free',action='store_true',help='wait for exclusive access and retain contended attempts')
    a=p.parse_args()
    failed=[]
    for scene in a.scenes:
        for arm in (a.arms or (['sg','stereo'] if ORDER.index(scene)%2==0 else ['stereo','sg'])):
            while True:
                try:
                    if a.wait_free and not (a.out/scene/arm/'done.json').is_file():
                        watcher=Watch()
                        if watcher.read()[1]:
                            print(scene,arm,'waiting for GPU',time.strftime('%H:%M:%S'),flush=True)
                            while watcher.read()[1]:
                                time.sleep(5)
                    print(scene,arm,'started',time.strftime('%H:%M:%S'),flush=True)
                    run(a,scene,arm)
                    break
                except Exception as exc:
                    if a.wait_free and str(exc) in ('GPU already in use','unverified GPU exclusivity'):
                        print(scene,arm,'excluded',str(exc),flush=True)
                        continue
                    import traceback
                    traceback.print_exc()
                    failed.append((scene,arm,type(exc).__name__))
                    break
    if failed:
        raise SystemExit(str(failed))
