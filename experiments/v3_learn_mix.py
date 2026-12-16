"""Resume the mixed-space matrix after verified trajectories and teachers exist.

Use --prepare-markers only when independent packet builders are already active.
That folder holds one prepare-SCENE.exit per worker with the final exit code.
Without markers, this process builds any missing packet/teacher files itself.
"""
import argparse
import csv
from pathlib import Path
import subprocess
import sys
import time

from splatgain.v3_learn_data import TRAIN


def ready(path):
    reported = False
    while not path.is_file():
        if not reported:
            print('waiting',path.name,flush=True)
            reported = True
        time.sleep(10)


def free_gpu(required_mib):
    while True:
        free = subprocess.check_output(
            ['nvidia-smi','-i','0','--query-gpu=memory.free','--format=csv,noheader,nounits'])
        if int(free.strip())>=required_mib:
            print('GPU free MiB',int(free.strip()),flush=True)
            return
        print('GPU busy, free MiB',int(free.strip()),flush=True)
        time.sleep(20)


def run(args):
    args.output.mkdir(exist_ok=True,parents=True)
    def child(script,*cmd):
        process = [sys.executable,'-B','experiments/v3_learn_'+script+'.py',*map(str,cmd)]
        subprocess.run(process,check=True)
    for scene in args.scenes:
        track = args.track_root/f'{scene}_40'/'track.csv'
        src = args.root/('rgbd_dataset_freiburg'+scene)
        for path in (src/'rgb.txt',src/'depth.txt',track,track.parent/'metrics.csv'):
            ready(path)
        with (track.parent/'metrics.csv').open() as f:
            metrics = next(csv.DictReader(f))
        if metrics['sequence']!=src.name or int(metrics['holdout'])!=40:
            raise ValueError('unexpected tracking role')
        with track.open() as f:
            trace = list(csv.DictReader(f))
        if len(trace)!=int(metrics['attempted']) or sum(bool(r['T_wc']) for r in trace)!=int(metrics['accepted']):
            raise ValueError('incomplete tracking log')
        if args.prepare_markers:
            code = args.prepare_markers/f'prepare-{scene}.exit'
            ready(code)
            if code.read_text().strip()!='0':
                raise RuntimeError('failed input worker '+scene)
        else:
            child('packet','build','--root',args.root,'--scene',scene,'--track',track,
                  '--output',args.cache)
            free_gpu(args.min_free_mib)
            child('train','teach','--cache',args.cache,'--samples',args.samples,'--scenes',scene)
    manifest = args.output/'windows.csv'
    if not manifest.exists():
        child('manifest','--track-root',args.track_root,'--cache',args.cache,'--scenes',*args.scenes,
              '--samples',args.samples,'--output',manifest)
    with manifest.open() as f:
        rows = list(csv.DictReader(f))
    for scene in args.scenes:
        if sum(int(r['selected']) for r in rows if r['scene']==scene)!=args.samples:
            raise ValueError('unexpected number of training windows')
    for seed in args.seeds:
        for arm in ('geo','plain','mlp'):
            dst = args.output/'fit'/f'{arm}_{seed}'
            if (dst/'model.pt').exists() and (dst/'steps.csv').exists():
                continue
            free_gpu(args.min_free_mib)
            child('batch','fit','--preflight',args.preflight,'--cache',args.cache,
                  '--scenes',*args.scenes,'--samples',args.samples,'--fit',args.output/'fit',
                  '--jobs',arm,'--seeds',seed,'--steps',args.steps,'--interval',96,'--depth',6,
                  '--width',768,'--tokens',1024,'--unroll',2)
    if not (args.output/'report'/'fit.csv').exists():
        child('report','--source',args.output/'fit','--target',args.output/'report',
              '--label','fit','--jobs','geo','plain','mlp','--seeds',*args.seeds)
    print('mixed training complete',flush=True)


if __name__=='__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root',type=Path,required=True)
    p.add_argument('--track-root',type=Path,required=True)
    p.add_argument('--cache',type=Path,required=True)
    p.add_argument('--prepare-markers',type=Path)
    p.add_argument('--preflight',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True)
    p.add_argument('--seeds',nargs='+',type=int,default=[11,29,47])
    p.add_argument('--scenes',nargs='+',choices=TRAIN,default=list(TRAIN))
    p.add_argument('--samples',type=int,default=96)
    p.add_argument('--steps',type=int,default=576)
    p.add_argument('--min-free-mib',type=int,default=12288)
    a = p.parse_args()
    if len(a.scenes)!=len(set(a.scenes)) or len(a.scenes)<2:
        p.error('at least two distinct sequences are required')
    run(a)
