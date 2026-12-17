"""Score independent streaming systems in their own first shared camera coordinates."""
from argparse import ArgumentParser
from pathlib import Path
from statistics import median
import json
import numpy as np
import cv2

from experiments.v3b_report import read,save
from experiments.v3c_lens import views,frame,file_hash
from experiments.v3c_score import paired
from experiments.v3c_reel_source import masks,movie,select
from experiments.v3d_track import match
from splatgain.v3.metrics import image_scores,pool,perception

ARMS=('sg','stereo')


def missing(index,arm,mode):
    return dict(arm=arm,index=index,mode=mode,status='no_reference')


def score(a):
    work=a.out/a.scene
    dest=work/'scores'
    if (dest/'systems.csv').exists():
        return
    dest.mkdir(parents=True,exist_ok=True)
    root=a.tum/('rgbd_dataset_freiburg'+a.scene)
    evidence=read(work/'tracking.csv')
    if [r['arm'] for r in evidence]!=list(ARMS) or len({r['manifest'] for r in evidence})!=1:
        raise ValueError('expected independently audited pair')
    cameras={}
    rgb={}
    timed=[]
    details=[]
    memory=[]
    comparisons=[]
    metrics={}
    refs={}
    lp=perception('cpu')
    for arm,info in zip(ARMS,evidence):
        folder=work/arm
        cfg=json.loads((folder/'done.json').read_text())
        path=folder/'readout'
        if cfg['sha']!=json.loads((path/'checked.json').read_text())['sha']:
            raise ValueError('stale evaluation')
        packets,cams=views(root,folder/'track.csv')
        cameras[arm]=cams
        valid=[i for i,T in enumerate(cams) if T is not None]
        trace=read(path/'render.csv')
        if [int(r['index']) for r in trace]!=valid:
            raise ValueError('incomplete readout')
        timed.extend(dict(arm=arm,**r) for r in trace)
        samples=read(folder/'output/measure.csv')
        if len(samples)!=int(info['samples']) or max(int(r['gpu_clients']) for r in samples)!=1:
            raise ValueError('GPU concurrency')
        memory.extend(dict(arm=arm,**r) for r in samples)
        if arm=='stereo':
            log=(folder/'output/run.log').read_text(errors='replace')
            if 'adapter stereo baseline 0.075' not in log or 'GT pose mapping:' in log:
                raise ValueError('check GOFusion input mode')
        rgb[arm]=np.load(path/'rgb.npy',mmap_mode='r',allow_pickle=False)
        scores={'depth':[],'moment':[],'raw':[]}
        for i in range(39,len(packets),40):
            if cams[i] is None:
                for k in scores:
                    scores[k].append(missing(i,arm,k))
                continue
            if i not in refs:
                refs[i]=frame(root,packets,cams,i)
            q=refs[i]
            with np.load(folder/'z'/f'{i}.npz',allow_pickle=False) as z:
                if str(z['sha'])!=cfg['sha'] or not np.array_equal(cams[i],z['pose']):
                    raise ValueError('wrong per-system camera')
                for k in scores:
                    stats=image_scores(z[k],rgb[arm][i].astype('f')/255.,q,lp if k=='depth' else None)
                    scores[k].append(dict(arm=arm,index=i,mode=k,status='ok',points=int(info['points']),**stats))
        ms=np.array([float(r['host_rgb_ms']) for r in trace])
        summary=dict(info,rgb_ms=float(np.median(ms)),rgb_p95_ms=float(np.percentile(ms,95)),
                     rgb_p99_ms=float(np.percentile(ms,99)),rgb_views=len(ms))
        for k,rows in scores.items():
            details.extend(rows)
            s=pool(rows)
            if k=='depth':
                summary.update(s)
            else:
                summary[k+'_cm']=s['hit_l1_cm']
                summary[k+'_miss']=s['miss_pct']
        metrics[arm]=summary
    if len({r['rays'] for r in metrics.values()})!=1:
        raise ValueError('changed held denominator')
    for i,q in refs.items():
        depths=[]
        for arm in ARMS:
            with np.load(work/arm/'z'/f'{i}.npz',allow_pickle=False) as z:
                depths.append(z['depth'])
        comparisons.append(dict(index=i,**paired(*depths,q.depth)))
    count=sum(r['common'] for r in comparisons)
    for arm,label in zip(ARMS,('sg','go')):
        metrics[arm]['common_pixels']=count
        metrics[arm]['common_cm']=100*sum(r[label+'_m'] for r in comparisons)/count if count else ''
        print(a.scene,arm,metrics[arm]['issued_ate_cm'],metrics[arm]['hit_l1_cm'],
              metrics[arm]['ok2_pct'],metrics[arm]['psnr_db'],flush=True)
    for k,rows in [('views',details),('paired',comparisons),('memory',memory),('render',timed),
                   ('clocks',read(work/'clocks.csv')),('systems',list(metrics.values()))]:
        if not (dest/(k+'.csv')).exists():
            save(dest/(k+'.csv'),rows)


def visual(a):
    work=a.out/a.scene
    folder=work/'footage'
    if (folder/'verified.csv').exists():
        return
    folder.mkdir(parents=True,exist_ok=True)
    root=a.tum/('rgbd_dataset_freiburg'+a.scene)
    packets,cams=views(root,work/'sg/track.csv')
    selected=select(cams)
    held=[i for i in range(39,len(cams),40) if cams[i] is not None]
    results=read(work/'scores/views.csv')
    movies=[np.load(work/arm/'readout/rgb.npy',mmap_mode='r',allow_pickle=False) for arm in ARMS]
    def panels(group):
        for i in group:
            q=frame(root,packets,cams,i)
            source=np.rint(q.rgb*255).astype('uint8')
            if group is selected:
                yield np.hstack([source,movies[0][i],movies[1][i]])
            else:
                gray=cv2.cvtColor(source,cv2.COLOR_RGB2GRAY)
                output=[source]
                colors=np.array([[14,29,42],[211,137,240],[40,211,175],[244,95,86],[96,157,246],[110,120,130]],'uint8')
                for arm in ARMS:
                    with np.load(work/arm/'z'/f'{i}.npz',allow_pickle=False) as z:
                        code=masks(q.depth,z['depth'])
                    rec,=[r for r in results if r['mode']=='depth' and r['arm']==arm and int(r['index'])==i]
                    for field,c in [('miss',1),('ok2',2),('near',3),('far',4)]:
                        if int(rec[field])!=int((code==c).sum()):
                            raise ValueError('image label mismatch')
                    panel=colors[code]
                    panel[code==5]=np.repeat((gray[code==5]*.55+36).astype('uint8')[:,None],3,axis=1)
                    output.append(panel)
                yield np.hstack(output)
    receipts=[]
    for key,group in [('rgb',selected),('error',held)]:
        path=folder/(key+'.mp4')
        movie(path,panels(group))
        cap=cv2.VideoCapture(str(path))
        n=0
        while cap.read()[0]:
            n+=1
        cap.release()
        if n!=len(group):
            raise ValueError('incomplete replay')
        receipts.append(dict(channel=key,scene=a.scene,count=n,sha=file_hash(path),indices=' '.join(map(str,group))))
    save(folder/'verified.csv',receipts)


if __name__=='__main__':
    p=ArgumentParser(description=__doc__)
    p.add_argument('scene')
    p.add_argument('--tum',type=Path,default=Path('../data/tum'))
    p.add_argument('--out',type=Path,default=Path('work/eval'))
    p.add_argument('--movie',action='store_true')
    args=p.parse_args()
    cv2.setNumThreads(1)
    score(args)
    if args.movie:
        visual(args)
