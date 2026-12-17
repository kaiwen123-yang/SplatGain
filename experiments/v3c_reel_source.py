"""Produce a private, evenly sampled three-panel replay and verified depth bands."""
from argparse import ArgumentParser
from pathlib import Path
import json
import subprocess
import cv2
import numpy as np

from experiments.v3b_report import read,save
from experiments.v3c_lens import frame,views,file_hash
from experiments.v3c_series import PLAN,layout

COUNT=240


def select(cams,count=COUNT):
    valid=[i for i,T in enumerate(cams) if T is not None]
    if len(valid)<count:
        raise ValueError('not enough cameras')
    return np.asarray(valid)[np.rint(np.linspace(0,len(valid)-1,count)).astype(int)].tolist()


def masks(depth,z):
    delta=z-depth.astype(float)
    return np.where(depth<=0,0,np.where((z<=0)|~np.isfinite(z),1,
                    np.where(abs(delta)<=.02,2,np.where(delta<-.1,3,np.where(delta>.1,4,5))))).astype('uint8')


def movie(dest,frames):
    cmd=['ffmpeg','-v','error','-n','-f','rawvideo','-s','1920x480','-pix_fmt','rgb24','-r','24',
         '-i','-','-an','-c:v','libx264','-threads','3','-crf','15','-pix_fmt','yuv420p',str(dest)]
    with subprocess.Popen(cmd,stdin=subprocess.PIPE) as proc:
        for rgb in frames:
            if rgb.shape!=(480,1920,3) or rgb.dtype!=np.uint8:
                raise ValueError('side by side requires matching raw grids')
            proc.stdin.write(rgb.tobytes())
        proc.stdin.close()
        if proc.wait():
            raise ValueError('video encoding failed')


def run(a):
    root,track=layout(a.scene,a.tum,a.tracks)
    packets,cams=views(root,track if a.scene!='1_desk' else None)
    if (len(packets),sum(c is not None for c in cams))!=(PLAN[a.scene][0],PLAN[a.scene][3]):
        raise ValueError('changed source')
    reads=[a.folder/'measured'/s/'readout' for s in ['00_sg','01_go']]
    scores=read(a.folder/'scores/views.csv')
    if not scores:
        raise ValueError('score the sealed maps before making the film')
    for path in reads:
        metadata=json.loads((path.parent/'done.json').read_text())
        if (metadata['track']!=file_hash(track) or
                metadata['map_sha']!=json.loads((path/'checked.json').read_text())['sha']):
            raise ValueError('invalid source')
    if (a.out/'verified.csv').exists():
        return
    a.out.mkdir(parents=True,exist_ok=True)
    samples=select(cams)
    gallery=[np.load(p/'rgb.npy',mmap_mode='r',allow_pickle=False) for p in reads]
    def image(i):
        rec=json.loads(packets[i][2])
        return cv2.imread(str(root/rec['rgb']))[:,:,::-1]
    if not (a.out/'rgb.mp4').exists():
        movie(a.out/'rgb.mp4',(np.hstack((image(i),gallery[0][i],gallery[1][i])) for i in samples))
    coverage=[]
    colors=np.asarray([[14,29,42],[211,137,240],[40,211,175],[250,99,84],[98,150,255],[115,133,149]],'uint8')
    def errors():
        for i in range(39,len(packets),40):
            if cams[i] is None:
                continue
            q=frame(root,packets,cams,i)
            gray=cv2.cvtColor(image(i),cv2.COLOR_RGB2GRAY)
            group=[image(i)]
            for j,p in enumerate(reads):
                z=np.load(p/f'{i}_bounded.npy',allow_pickle=False)
                code=masks(q.depth,z)
                row,=[r for r in scores if r['mode']=='bounded' and r['trial']==str(j) and int(r['index'])==i]
                if any(int(row[k])!=int((code==c).sum()) for k,c in [('ok2',2),('miss',1),('near',3),('far',4)]):
                    raise ValueError(('changed overlay',i,j))
                overlay=colors[code]
                overlay[code==5]=np.repeat((.56*gray[code==5]+39).astype('uint8')[:,None],3,axis=1)
                group.append(overlay)
            coverage.append(i)
            yield np.hstack(group)
    if not (a.out/'error.mp4').exists():
        movie(a.out/'error.mp4',errors())
    else:
        for _ in errors():
            pass
    if len(coverage)!=PLAN[a.scene][4]:
        raise ValueError('query support')
    records=[]
    for k,indices in [('rgb',samples),('error',coverage)]:
        path=a.out/(k+'.mp4')
        cap=cv2.VideoCapture(str(path))
        n=0
        while cap.read()[0]:
            n+=1
        cap.release()
        if n!=len(indices):
            raise ValueError('incomplete film')
        records.append(dict(scene=a.scene,channel=k,sha=file_hash(path),count=n,indices=' '.join(map(str,indices))))
    save(a.out/'verified.csv',records)
    print(a.scene,len(samples),len(coverage))


if __name__=='__main__':
    p=ArgumentParser(description=__doc__)
    p.add_argument('scene',choices=list(PLAN))
    for name in ('folder','out','tum','tracks'):
        p.add_argument('--'+name,type=Path,required=True)
    cv2.setNumThreads(1)
    run(p.parse_args())
