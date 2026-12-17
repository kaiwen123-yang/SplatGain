"""Matched, separate-process TUM mapping benchmark on a single NVIDIA GPU."""
from argparse import ArgumentParser
from pathlib import Path
import csv
import ctypes as ct
import hashlib
import json
import os
import subprocess
import sys
import time

from experiments.v3_external import export,trial,file_hash,APP,REV


def slots(track):
    with track.open() as stream:
        data=list(csv.DictReader(stream))
    return [int(r['index']) for r in data if r['T_wc'] and int(r['index'])%8==0]


class Memory(ct.Structure):
    _fields_=[(k,ct.c_ulonglong) for k in ('total','free','used')]


class Watch:
    """Poll total board allocation relative to idle. Reject other compute clients."""
    def __init__(self):
        self.lib=ct.CDLL('libnvidia-ml.so.1')
        self.handle=ct.c_void_p()
        self.checked(self.lib.nvmlInit_v2())
        n=ct.c_uint()
        self.checked(self.lib.nvmlDeviceGetCount_v2(ct.byref(n)))
        if n.value!=1:
            raise ValueError('requires a single visible device')
        self.checked(self.lib.nvmlDeviceGetHandleByIndex_v2(0,ct.byref(self.handle)))
        title=ct.create_string_buffer(128)
        self.checked(self.lib.nvmlDeviceGetName(self.handle,title,len(title)))
        self.name=title.value.decode()
    @staticmethod
    def checked(code):
        if code:
            raise RuntimeError('NVML status '+str(code))
    def read(self):
        mem=Memory()
        self.checked(self.lib.nvmlDeviceGetMemoryInfo(self.handle,ct.byref(mem)))
        n=ct.c_uint(0)
        code=self.lib.nvmlDeviceGetComputeRunningProcesses_v3(self.handle,ct.byref(n),None)
        if code not in (0,7):
            self.checked(code)
        return mem.used,n.value
    def run(self,cmd,**kwargs):
        kwargs.pop('check')
        idle,clients=self.read()
        if clients:
            raise RuntimeError('GPU already in use')
        samples=[]
        start=time.perf_counter()
        with subprocess.Popen(cmd,**kwargs) as proc:
            while True:
                used,n=self.read()
                samples.append((time.perf_counter()-start,used,n))
                pid,status,ru=os.wait4(proc.pid,os.WNOHANG)
                if pid:
                    proc.returncode=os.waitstatus_to_exitcode(status)
                    break
                time.sleep(.01)
            wall=time.perf_counter()-start
        with (kwargs['cwd']/'measure.csv').open('x') as f:
            writer=csv.writer(f,lineterminator='\n')
            writer.writerow(['elapsed_s','device_bytes','gpu_clients'])
            writer.writerows(samples)
        if proc.returncode:
            raise subprocess.CalledProcessError(proc.returncode,cmd)
        clients=max(x[2] for x in samples)
        if clients!=1:
            raise RuntimeError('unverified GPU exclusivity')
        self.measured=dict(device=self.name,elapsed_s=wall,cpu_s=ru.ru_utime+ru.ru_stime,
                           rss_mib=ru.ru_maxrss/1024,idle_mib=idle/2**20,
                           gpu_mib=(max(x[1] for x in samples)-idle)/2**20,samples=len(samples),
                           clients=clients,cores=len(os.sched_getaffinity(0)),poll_ms=10)


def run(a):
    work=a.out.resolve()
    work.mkdir(parents=True,exist_ok=True)
    w=Watch()
    track_sha=file_hash(a.track)
    scene=a.root.name.removeprefix('rgbd_dataset_freiburg')
    expected=slots(a.track)
    if not expected or expected[0]!=0:
        raise ValueError('missing first packet')
    for i,method in enumerate(a.order):
        label=f'{i:02}_{method}'
        dst=work/label
        if (dst/'done.json').exists():
            old=json.loads((dst/'done.json').read_text())
            if (old['track']!=track_sha or old['method']!=method or old['mode']!=a.mode or
                    old.get('scene','1_desk')!=scene or
                    (method=='go' and old['binary']!=file_hash(a.install/a.go_dir/APP))):
                raise ValueError('stale run')
            continue
        if dst.exists():
            dst.rename(work/(label+'.incomplete-'+str(time.time_ns())))
        dst.mkdir()
        ids,target=export(a.root,dst/'mav0',a.track)
        if ids!=expected:
            raise ValueError('wrong mapping slots')
        (dst/'mav0/indices.json').write_text(json.dumps(ids))
        digest=hashlib.sha256((dst/'mav0/gt_trajectory.csv').read_bytes())
        for j in range(len(ids)):
            for stream in ['rgb0','depth0']:
                digest.update((dst/'mav0'/stream/'data'/f'm{j:05}.png').read_bytes())
        row=dict(method=method,mode=a.mode,trial=i,track=track_sha,inputs=digest.hexdigest(),
                 scene=scene,sent=len(ids),variant=a.go_dir)
        folder=dst/'output'
        if method=='sg':
            folder.mkdir()
            cmd=[sys.executable,'-B','experiments/v3c_map.py','--input',str(dst/'mav0'),'--output',str(folder)]
            # Resolve PYTHONPATH once, matching the separate C++ process launch.
            cmd[2]=str(Path(cmd[2]).resolve())
            env=dict(os.environ,PYTHONPATH=os.pathsep.join(os.path.abspath(x) for x in sys.path))
            with (folder/'run.log').open('xb') as log:
                w.run(cmd,cwd=folder,stdout=log,stderr=subprocess.STDOUT,check=True,env=env)
            report=json.loads((folder/'map.json').read_text())
            if (report['steps']!=32 or report['integrated']!=len(ids)
                    or not 1<=report['seen']<=min(96,len(ids))):
                raise ValueError('changed D5 schedule')
            model=folder/'map.npz'
            row.update(report)
            row.update(map_sha=file_hash(model))
        else:
            def external(cmd,**kwargs):
                kwargs['env']['LD_LIBRARY_PATH']=a.libraries
                w.run(cmd,**kwargs)
            binary=a.install/(a.go_dir if method=='go' else 'build')/APP
            receipt=trial(a.install,binary.resolve(),folder,method=='go','dn',ids,target,True,
                          map_only=a.mode=='bench',runner=external)
            if method=='go' and receipt['integrated_ids']!=ids:
                raise ValueError('GOFusion did not consume all poses')
            (dst/'receipt.json').write_text(json.dumps(receipt))
            model,=(folder/'gs/merged').glob('iteration_*/point_cloud.ply')
            summary,=folder.glob('*run_summary.csv')
            with summary.open() as stream:
                meta,=csv.DictReader(stream)
            row.update(map_sha=receipt['ply'],binary=receipt['binary'],source=REV,points=receipt['points'],
                       integrated=receipt['integrated'],internal_s=float(meta['total_processing_time_sec']),
                       refine_s=float(meta['global_opt_time_sec']),keyframes=int(meta['keyframes']))
        row.update(**w.measured,map_mib=model.stat().st_size/2**20)
        row.update(fps=row['integrated']/row['elapsed_s'])
        (dst/'done.json').write_text(json.dumps(row)+'\n')
        print(label,row['integrated'],row['points'],round(row['elapsed_s'],3),
              round(row['gpu_mib'],1),round(row['rss_mib'],1),flush=True)


if __name__=='__main__':
    parser=ArgumentParser(description=__doc__)
    for name in ['root','track','install','out']:
        parser.add_argument('--'+name,type=Path,required=True)
    parser.add_argument('--libraries',required=True)
    parser.add_argument('--go-dir',choices=['equal','reopen'],default='equal')
    parser.add_argument('--mode',choices=('bench','check'),default='bench')
    parser.add_argument('--order',nargs='+',choices=('sg','go','original'),
                        default=['sg','go','go','sg','go','sg','sg','go'])
    run(parser.parse_args())
