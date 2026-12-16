"""Run a restartable training/evaluation matrix with step-based completion.

Invoke under tmux after private caches, teachers and the real preflight are
ready. Each failed child is logged and attempted once more. No epoch timeout.
"""
from argparse import ArgumentParser
import csv
from pathlib import Path
import subprocess
import sys
import time

from splatgain.v3_learn_data import TRAIN


def run(job, command, done, log, *, stale=None):
    if done.exists():
        print('already complete',job,flush=True)
        return True
    for retry in (0,1):
        log.parent.mkdir(exist_ok=True,parents=True)
        if stale is not None and stale.is_dir():
            stale.rename(stale.with_name(stale.name+'.incomplete.'+str(time.time_ns())))
        with log.open('a',encoding='utf8') as f:
            print('attempt',retry,'job',job,file=f,flush=True)
            rc = subprocess.call([sys.executable,'-B',*map(str,command)],
                                 stdout=f,stderr=subprocess.STDOUT)
            print('exit',rc,file=f)
        if rc==0 and done.is_file():
            print('complete',job,flush=True)
            return True
    print('failed',job,flush=True)
    return False


def config(label):
    if label in ('geo','mlp','plain','off'):
        return label,'full'
    if label not in ('no_history','no_camera','no_competition','no_solve',
                     'no_future','wrong_visibility'):
        raise ValueError('unsupported ablation')
    return 'geo',label


def execute(args):
    failures = []
    if args.mode=='fit':
        if not args.preflight:
            raise ValueError('real preflight required')
        with args.preflight.open() as f:
            rows = list(csv.DictReader(f))
        # A real optimizer step must produce a genuine changed map. Keep the
        # initial all-keep diagnostic distinct; never manufacture an edit.
        depth_rows = [r for r in rows if int(r['width'])==args.width and int(r['depth'])==args.depth]
        passed = [r for r in depth_rows if int(r['tokens'])==args.tokens
                  and r['status'] in ('ok','kept_initial') and int(r['post_changed'])
                  and (not r.get('post_sha') or r['post_sha']!=r['input_sha'])]
        if not passed or not any(r['resume_loss_abs'] and
                                 float(r['resume_loss_abs'])<=1e-5 for r in depth_rows):
            raise ValueError('shape or checkpoint unverified')
        if not int(passed[0]['changed']):
            print('initially all keep, post-step write and same-depth restore verified',flush=True)
    for seed in args.seeds:
        for label in args.jobs:
            arm,route = config(label)
            job = f'{label}_{seed}'
            model = args.fit/job/'model.pt'
            if args.mode=='fit':
                cmd = ['experiments/v3_learn_train.py','fit','--cache',args.cache,
                       '--scenes',*args.scenes,'--kind',arm,'--route',route,'--folder',
                       model.parent,'--seed',seed,'--steps',args.steps,'--depth',args.depth,
                       '--width',args.width,'--tokens',args.tokens,'--unroll',args.unroll,
                       '--samples',args.samples,'--save-every',args.interval]
                if not run(job,cmd,model.parent/'steps.csv',args.fit/f'{job}.log'):
                    failures.append(job)
            else:
                if args.follow_fit:
                    if not model.is_file():
                        print('waiting for',job,flush=True)
                    while not model.is_file() and not args.follow_fit.is_file():
                        time.sleep(6)
                if not model.is_file():
                    failures.append(job)
                    continue
                for seq in args.dev:
                    if args.min_free_mib:
                        from experiments.v3_learn_mix import free_gpu
                        free_gpu(args.min_free_mib)
                    dst = args.output/f'1_{seq}_{job}'
                    base = seq if seq in ('desk','xyz') else '1_'+seq
                    track = (args.track_root/f'{base}_40'/'track.csv' if args.tracker=='adjacent'
                             else args.track_root/seq/args.tracker/'track.csv')
                    cmd = ['experiments/v3_learn_eval.py','--scene','1_'+seq,
                           '--root',args.root,'--arm',arm,'--track',track,
                           '--folder',dst,'--checkpoint',model,'--final-refit',args.refit]
                    if args.propagate:
                        cmd.append('--propagate')
                    if not run(dst.name,cmd,dst/'scores.csv',dst.with_suffix('.log'),stale=dst):
                        failures.append(dst.name)
    if failures:
        raise RuntimeError('failed jobs: '+str(failures))


if __name__=='__main__':
    p = ArgumentParser(description=__doc__)
    p.add_argument('mode',choices=('fit','eval'))
    p.add_argument('--preflight',type=Path)
    p.add_argument('--cache',type=Path)
    p.add_argument('--scenes',nargs='+',choices=TRAIN)
    p.add_argument('--samples',type=int,default=96)
    p.add_argument('--depth',type=int,default=6)
    p.add_argument('--tokens',type=int,default=1024)
    p.add_argument('--width',type=int,default=768)
    p.add_argument('--unroll',type=int,default=2)
    p.add_argument('--interval',type=int,default=128)
    p.add_argument('--steps',type=int,default=512)
    p.add_argument('--fit',type=Path,required=True)
    p.add_argument('--jobs',nargs='+',default=['geo','plain','mlp'])
    p.add_argument('--seeds',type=int,nargs='+',default=[11,29,47])
    p.add_argument('--root',type=Path)
    p.add_argument('--track-root',type=Path)
    p.add_argument('--tracker',default='adjacent')
    p.add_argument('--refit',type=int,default=0)
    p.add_argument('--propagate',action='store_true')
    p.add_argument('--dev',nargs='+',default=['desk','xyz'])
    p.add_argument('--output',type=Path)
    p.add_argument('--follow-fit',type=Path,help='wait until model or training exit marker')
    p.add_argument('--min-free-mib',type=int,default=0)
    a = p.parse_args()
    if a.mode=='fit' and not (a.cache and a.scenes):
        p.error('specify cache and training rooms')
    if a.mode=='eval' and not (a.root and a.track_root and a.output):
        p.error('specify TUM root, track root and results directory')
    execute(a)
