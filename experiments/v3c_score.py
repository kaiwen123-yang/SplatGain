"""Pool predeclared held views, retain native RGB, and compare common depth hits."""
from argparse import ArgumentParser
import json
from pathlib import Path
from statistics import mean,median
import subprocess

import cv2
import numpy as np
from experiments.v3b_report import read,save
from experiments.v3c_lens import frame,views
from splatgain.v3.metrics import image_scores,perception,pool

ORDER=['sg','go','go','sg','go','sg','sg','go']
QUERY=list(range(39,573,40))
AXES=['psnr_db','ssim','lpips_squeeze','hit_l1_cm','l1_miss1m_cm','ok2_pct','ok5_pct',
      'ok10_pct','near_pct','far_pct','miss_pct','edge2_pct','edge5_pct','edge10_pct','common_cm']
PERF=['elapsed_s','fps','cpu_s','rss_mib','gpu_mib','map_mib','points',
      'rgb_ms','p95_ms','p99_ms','rgb_fps']


def validate(rows,writes=72):
    if [r['method'] for r in rows]!=ORDER or list(range(8))!=[int(r['trial']) for r in rows]:
        raise ValueError('expected four interleaved rounds')
    for k in ('inputs','track','device','cores'):
        if len({r[k] for r in rows})!=1:
            raise ValueError('incomparable '+k)
    for r in rows:
        if (int(r['integrated'])!=writes or r['mode']!='bench' or int(r['clients'])!=1
                or int(r['samples'])<100 or float(r['gpu_mib'])<=0):
            raise ValueError('unverified process or input')
        recent=max(1,writes//5)
        past=writes-recent
        seen=sum(min(32,n) for n in [recent,past//2,(past+1)//2])
        if r['method']=='sg' and (int(r['seen'])!=seen or int(r['steps'])!=32):
            raise ValueError('unmatched optimization')
    if len({r['binary'] for r in rows if r['method']=='go'})!=1:
        raise ValueError('changed binary')


def summarize(rows,writes=72,queries=14):
    validate(rows,writes)
    for method in ['sg','go']:
        part=[r for r in rows if r['method']==method]
        result=dict(method=method,runs=4,queries=queries,writes=writes)
        for k in AXES+PERF:
            items=[float(r[k]) for r in part]
            result[k]=(mean if k in AXES else median)(items)
            result[k+'_min']=min(items)
            result[k+'_max']=max(items)
        yield result


def paired(z1,z2,truth):
    support=(truth>0)&(z1>0)&(z2>0)&np.isfinite(z1)&np.isfinite(z2)
    errors=[np.abs(z-truth.astype(float)) for z in (z1,z2)]
    ok=[(truth>0)&(z>0)&(e<=.02) for z,e in zip((z1,z2),errors)]
    return dict(common=int(support.sum()),sg_m=float(errors[0][support].sum()),
                go_m=float(errors[1][support].sum()),sg_only=int((ok[0]&~ok[1]).sum()),
                go_only=int((ok[1]&~ok[0]).sum()))


def score(a):
    packets,cams=views(a.root,getattr(a,'track',None))
    query=list(range(39,len(packets),40))
    camera_ids=[i for i,T in enumerate(cams) if T is not None]
    refs={i:frame(a.root,packets,cams,i) for i in query if cams[i] is not None}
    valid_pixels=sum(int((q.depth>0).sum()) for q in refs.values())
    writes=getattr(a,'writes',72)
    folders=[a.runs/f'{i:02}_{m}' for i,m in enumerate(ORDER)]
    rows=[json.loads((p/'done.json').read_text()) for p in folders]
    validate(rows,writes)
    lp=perception(getattr(a,'metric_device','cuda'))
    detail,common,raw,speed,mem=[],[],[],[],[]
    for j,path in enumerate(folders):
        q=rows[j]
        out=path/'readout'
        tag=dict(trial=j,method=q['method'])
        checked=json.loads((out/'checked.json').read_text())
        if checked['sha']!=q['map_sha'] or checked['cameras']!=len(camera_ids):
            raise ValueError('render hash mismatch')
        times=read(out/'render.csv')
        if [int(r['index']) for r in times]!=camera_ids:
            raise ValueError('incomplete rendering')
        speed.extend([{**tag,**r} for r in times])
        samples=read(path/'output/measure.csv')
        if len(samples)!=int(q['samples']):
            raise ValueError('missing resource measurements')
        mem.extend([{**tag,**r} for r in samples])
        ms=np.array([float(r['host_rgb_ms']) for r in times])
        q.update(rgb_ms=float(np.median(ms)),p95_ms=float(np.percentile(ms,95)),
                 p99_ms=float(np.percentile(ms,99)),rgb_fps=float(1000/ms.mean()))
        movies=np.load(out/'rgb.npy',mmap_mode='r',allow_pickle=False)
        for mode in getattr(a,'modes',['bounded','raw']):
            batch=[]
            for i in query:
                if i not in refs:
                    batch.append(dict(**tag,index=i,mode=mode,status='no_reference'))
                    continue
                view=refs[i]
                z=np.load(out/f'{i}_{mode}.npy',allow_pickle=False)
                result=image_scores(z,movies[i].astype('f')/255.,view,lp if mode=='bounded' else None)
                line=dict(**tag,index=i,mode=mode,points=q['points'],status='ok',**result)
                batch.append(line)
            stats=pool(batch)
            if stats['rays']!=valid_pixels or stats['scored']!=len(refs):
                raise ValueError('changed ground-truth support')
            if mode=='bounded':
                q.update(stats)
            else:
                raw.append(dict(**tag,mode=mode,**stats))
            detail.extend(batch)
        print(q['method'],j,q['psnr_db'],q['hit_l1_cm'],flush=True)
    for j in range(0,len(rows),2):
        sg,go=sorted((j,j+1),key=lambda k:rows[k]['method'],reverse=True)
        assert rows[sg]['method']=='sg' and rows[go]['method']=='go'
        contrasts=[]
        for i,view in refs.items():
            zs=[np.load(folders[k]/'readout'/f'{i}_bounded.npy',allow_pickle=False) for k in (sg,go)]
            dif=paired(*zs,view.depth)
            contrasts.append(dict(pair=j//2,sg_trial=sg,go_trial=go,index=i,**dif))
        common.extend(contrasts)
        hits=sum(c['common'] for c in contrasts)
        for idx in [sg,go]:
            r=rows[idx]
            r['common_cm']=100*sum(c[r['method']+'_m'] for c in contrasts)/hits
        if sum(c['sg_only']-c['go_only'] for c in contrasts)!=round((rows[sg]['ok2_pct']-rows[go]['ok2_pct'])*valid_pixels/100):
            raise ValueError('pixel partition mismatch')
    a.out.mkdir(parents=True,exist_ok=False)
    for name,table in [('runs',rows),('summary',list(summarize(rows,writes,len(query)))),('paired',common),
                       ('raw',raw),('views',detail),('render',speed),('memory',mem)]:
        save(a.out/(name+'.csv'),table)


def movie(a):
    # Pair 0 is fixed before looking at scores. In-between views are visualization only.
    packets,cams=views(a.root)
    folders=[a.runs/'00_sg/readout',a.runs/'01_go/readout']
    movies=[np.load(p/'rgb.npy',mmap_mode='r',allow_pickle=False) for p in folders]
    a.out.mkdir(parents=True,exist_ok=False)
    command=['ffmpeg','-v','error','-n','-f','rawvideo','-s','1920x480','-pix_fmt','rgb24',
             '-r','24','-i','-','-an','-c:v','libx264','-threads','4','-crf','15','-pix_fmt','yuv420p',
             str(a.out/'comparison.mp4')]
    with subprocess.Popen(command,stdin=subprocess.PIPE) as p:
        for i in range(573):
            view=frame(a.root,packets,cams,i)
            rgb=np.rint(view.rgb*255).astype('uint8')
            panels=np.hstack([rgb,movies[0][i],movies[1][i]])
            p.stdin.write(panels.tobytes())
            if i in QUERY:
                z=[np.load(f/f'{i}_bounded.npy',allow_pickle=False) for f in folders]
                codes=[]
                for surface in z:
                    err=surface-view.depth.astype(float)
                    code=np.where(view.depth<=0,0,np.where(surface<=0,1,np.where(abs(err)<=.02,2,
                                  np.where(err<-.10,3,np.where(err>.10,4,5))))).astype('uint8')
                    codes.append(code)
                np.savez_compressed(a.out/f'{i}.npz',masks=np.stack(codes),panels=panels)
        p.stdin.close()
        if p.wait():
            raise RuntimeError('video encoding failed')


if __name__=='__main__':
    p=ArgumentParser(description=__doc__)
    p.add_argument('action',choices=['movie','score'])
    for name in ['root','runs','out']:
        p.add_argument('--'+name,type=Path,required=True)
    a=p.parse_args()
    cv2.setNumThreads(1)
    (movie if a.action=='movie' else score)(a)
