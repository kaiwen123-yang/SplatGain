"""Audit independent trajectories only after the corresponding programs exit."""
from argparse import ArgumentParser
from pathlib import Path
from bisect import bisect_left
import csv
import json
import re
from statistics import mean

import numpy as np
from scipy.spatial.transform import Rotation
from splatgain.v3.tum import pairs,poses,role
from splatgain.v3.trajectory import evaluate
from experiments.v3b_report import save,read
from experiments.v3d_input import records
from experiments.v3c_duel import file_hash


def match(stamps,value):
    j=bisect_left(stamps,value)
    k=min(range(max(0,j-1),min(len(stamps),j+1)),key=lambda v:abs(stamps[v]-value))
    if abs(stamps[k]-value)>256:
        raise ValueError('unassociated camera timestamp')
    return k


def parse(folder,arm,packet_list):
    ids=[int(r['id']) for r in packet_list]
    stamps=[round(r['timestamp']*1e9) for r in packet_list]
    traces={}
    for mode in ('issued','final'):
        est={}
        duplicates=0
        if arm=='sg':
            path=folder/('issued.csv' if mode=='issued' else 'corrected.csv')
            lines=read(path)
            if ids!=[int(r['index']) for r in lines] or stamps!=[int(r['ns']) for r in lines]:
                raise ValueError('sensor exposure changed')
            est={int(r['index']):np.array(json.loads(r['T_wc'])) for r in lines if r['T_wc']}
        else:
            path=folder/('okvis2-slam_trajectory.csv' if mode=='issued'
                         else 'okvis2-slam-final-ba-gs_trajectory.csv')
            with path.open() as f:
                lines=list(csv.reader(f))[1:]
            for r in lines:
                i=ids[match(stamps,int(r[0]))]
                if i in est:
                    if mode!='issued':
                        raise ValueError('repeated terminal camera')
                    duplicates+=1
                    continue
                v=np.asarray(r[1:8],float)
                if not np.isfinite(v).all() or abs(np.linalg.norm(v[3:])-1)>1e-4:
                    raise ValueError('non-rigid output')
                T=np.eye(4)
                T[:3,:3]=Rotation.from_quat(v[3:]).as_matrix()
                T[:3,3]=v[:3]
                est[i]=T
        traces[mode]=est
        traces[mode+'_duplicates']=duplicates
    return traces


def measures(est,truth,ids):
    A=np.stack([est[i] for i in ids])
    B=np.stack([truth[i] for i in ids])
    result=evaluate(A,B)
    a=np.linalg.solve(A[0],A)
    b=np.linalg.solve(B[0],B)
    delta=np.linalg.solve(b,a)
    angles=Rotation.from_matrix(delta[:,:3,:3]).magnitude()
    return dict(ate_cm=result['ate_rmse_m']*100,rpe_mm=result['rpe_translation_rmse_m']*1000,
                rpe_deg=np.degrees(result['rpe_rotation_rmse_rad']),
                first_cm=np.sqrt(np.mean(np.sum(delta[:,:3,3]**2,axis=1)))*100,
                first_deg=np.degrees(np.sqrt(np.mean(angles**2))),
                distance_m=float(np.linalg.norm(np.diff(A[:,:3,3],axis=0),axis=1).sum()),
                reference_m=float(np.linalg.norm(np.diff(B[:,:3,3],axis=0),axis=1).sum()))


def audit_packets(stream,trace,meta,folder):
    arm=meta['arm']
    ids=[int(r['id']) for r in stream]
    offered=[i for i in ids if i%8==0]
    missing=[i for i in ids if i not in trace['issued']]
    if len(trace['issued'])!=meta['poses'] or len(ids)!=meta['attempts']:
        raise ValueError('trajectory count')
    if arm=='sg':
        used=[i for i in offered if i in trace['issued']]
        rejected=0
    else:
        if (folder/'mav0/gt_trajectory.csv').exists():
            raise ValueError('supplied pose stream')
        grid=[round(r['timestamp']*1e9) for r in stream]
        for name in ['cam0','cam1','depth0','rgb0']:
            with (folder/'mav0'/name/'data.csv').open() as src:
                stamps=[int(r[0]) for r in list(csv.reader(src))[1:]]
            if stamps!=[t for i,t in zip(ids,grid) if name.startswith('cam') or i%8==0]:
                raise ValueError('inconsistent camera stream')
        log=(folder/'run.log').read_text(errors='replace')
        entries=re.findall(r'SG8 RETURN (\d+) (\d+)',log)
        used=[ids[match(grid,int(r))] for r,t in entries]
        if any(match(grid,int(x))!=match(grid,int(y)) for x,y in entries):
            raise ValueError('mismatched color and depth')
        rejected=log.count('TRACKING FAILURE')
    if (len(used)!=len(set(used)) or set(used)-set(offered)
            or len(used)!=meta['integrated'] or used!=sorted(used)):
        raise ValueError(('integration ledger',len(used),meta['integrated']))
    return dict(missing=len(missing),missing_indices=' '.join(map(str,missing)),
                lost_writes=' '.join(str(i) for i in offered if i not in used),
                coverage_pct=100*len(trace['issued'])/len(ids),reported_failures=rejected)


def evaluate_scene(a):
    base=a.out/a.scene
    packets,_=pairs(a.tum/('rgbd_dataset_freiburg'+a.scene))
    sensor=a.sensors/a.scene
    stream=list(records(sensor))
    ids=[int(r['id']) for r in stream]
    if ids!=[i for i in range(len(packets)) if role(i,40)=='sensor']:
        raise ValueError('unfair frame selection')
    if any((r['timestamp'],r['depth_time'])!=packets[i][:2] for i,r in zip(ids,stream)):
        raise ValueError('timing mismatch')
    paths={arm:(a.source/a.scene/arm).resolve() for arm in a.arms}
    meta={arm:json.loads((path/'done.json').read_text()) for arm,path in paths.items()}
    if any(r['manifest']!=file_hash(sensor/'sensor.jsonl') for r in meta.values()):
        raise ValueError('wrong input hash')
    tr={k:parse(p,k,stream) for k,p in paths.items()}
    # Reference access starts after both done stamps and independent traces.
    root=a.tum/('rgbd_dataset_freiburg'+a.scene)
    lookup=poses(root,[packets[i][0] for i in ids])
    truth={i:lookup[packets[i][0]] for i in ids if packets[i][0] in lookup}
    allposes=poses(root,[t for t,d,line in packets])
    common=sorted(set(truth).intersection(*(set(record[mode]) for record in tr.values()
                                           for mode in ('issued','final'))))
    first=next(i for i in common if packets[i][0] in allposes)
    out=[]
    journal=[]
    for arm,path in paths.items():
        target=base/arm
        target.mkdir(parents=True,exist_ok=True)
        if not (target/'output').exists():
            (target/'output').symlink_to(path,target_is_directory=True)
        row=dict(meta[arm],**audit_packets(stream,tr[arm],meta[arm],path))
        row.update(common=len(common),origin=first,matched_reference=len(truth),
                   duplicates=tr[arm]['issued_duplicates'])
        for mode in ('issued','final'):
            data=tr[arm][mode]
            stats=measures(data,truth,common)
            row.update({mode+'_'+k:v for k,v in stats.items()})
            avail=sorted(set(data)&set(truth))
            row[mode+'_available']=len(avail)
            row[mode+'_available_cm']=measures(data,truth,avail)['ate_cm']
        out.append(row)
        camera=[]
        for i in ids:
            T=tr[arm]['final'].get(i)
            camera.append(dict(index=i,rgb_time=packets[i][0],depth_time=packets[i][1],
                               T_wc='' if T is None or i<first else json.dumps(T.tolist(),separators=(',',':'))))
            journal.append(dict(scene=a.scene,arm=arm,index=i,reference=int(i in truth),
                                common=int(i in common),issued=int(i in tr[arm]['issued']),final=int(T is not None)))
        save(target/'track.csv',camera)
        updated=dict(row,method='sg' if arm=='sg' else 'go',mode='bench',map_sha=row['sha'],
                     track=file_hash(target/'track.csv'))
        (target/'done.json').write_text(json.dumps(updated)+'\n')
        print(arm,len(common),first,row['issued_ate_cm'],row['final_ate_cm'],row['missing'],row['lost_writes'],flush=True)
    save(base/'clocks.csv',journal)
    save(base/'tracking.csv',out)


if __name__=='__main__':
    p=ArgumentParser(description=__doc__)
    p.add_argument('scene')
    p.add_argument('--arms',nargs='+',default=['sg','stereo'])
    for k,default in [('tum','../data/tum'),('sensors','work/sensors'),('source','work/formal'),('out','work/eval')]:
        p.add_argument('--'+k,type=Path,default=Path(default))
    evaluate_scene(p.parse_args())
