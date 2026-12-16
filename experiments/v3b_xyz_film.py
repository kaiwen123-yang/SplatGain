"""Narrated-by-labels review of all held xyz views, using local measured images."""
from argparse import ArgumentParser
from pathlib import Path
from subprocess import Popen,PIPE

import numpy as np
from PIL import Image
from experiments.v3_explain_video import panel,read,WIDTH,HEIGHT,AQUA,MUTED,WHITE,GOLD,RED
from experiments.v3_video_compare import ffmpeg,verify

NAMES=[('rgb','相机实拍'),('seed','原融合'),('pose_guard','仅换轨迹重建'),('guard','同轨迹加网络改图')]


def compose(a,i,data,mask):
    im,pen,put=panel(a,f'TUM    /    fr1/xyz      ·      视角 {i:04d}      ·      末图回看')
    put(36,116,'右侧两列分别与左邻比较' if mask else '精细深度变准了，主要来自相机轨迹的改变',34,WHITE,True)
    if mask:
        for x,c,text in [(608,AQUA,'修好'),(786,RED,'变坏'),(965,GOLD,'2 厘米内正确'),(1220,MUTED,'未跨阈值')]:
            pen.rounded_rectangle((x,103,x+25,128),4,fill=c)
            put(x+36,116,text,22)
    gray=np.asarray(Image.fromarray(data['rgb']).convert('L'))
    old=None
    for j,(name,title) in enumerate(NAMES):
        x=32+j*349
        put(x,183,title,27,AQUA if j==2 else WHITE,True)
        if j:
            codes=data[name+'_mask']
            ok=(codes==2)
            n=int((codes>0).sum())
            if mask:
                img=np.repeat((gray*.70+25).astype('uint8')[...,None],3,axis=-1)
                img[codes==0]=(17,35,49)
                if old is None:
                    img[ok]=(255,209,109)
                else:
                    img[ok&~old]=(87,228,197)
                    img[old&~ok]=(255,92,89)
            else:
                img=data[name]
            put(x,518,f'{100*ok.sum()/n:.2f}%',33,WHITE,True)
            put(x,579,f"{float(data[name+'_cm']):.2f} cm",33,WHITE,True)
            if old is not None:
                put(x,638,f'+{(ok&~old).sum():,}',25,AQUA,True)
                put(x+142,638,f'−{(old&~ok).sum():,}',25,RED,True)
            else:
                put(x,638,'比较起点',23,MUTED)
            old=ok
        else:
            img=data[name]
            for h,text in enumerate(['2 厘米内正确率 ↑','命中深度平均误差 ↓','修好 / 变坏的像素数']):
                put(x,518+h*60,text,23,MUTED)
        im.paste(Image.fromarray(img).resize((328,246),Image.Resampling.LANCZOS),(x,220))
    pen.line((34,686,1405,686),fill='#345060',width=2)
    put(35,721,'19 个视角合计    2 厘米内正确率     原融合 33.72%     仅换轨迹 51.43%     再加网络改图 51.54%',24,GOLD,True)
    put(35,771,'中间的重建沿用审核版已产生的相机轨迹及锚点修订，仅作离线分析。平均深度误差从 6.70 增至 7.48 厘米。',21,MUTED)
    return im


def run(a):
    rows=[r for r in read(a.table) if r['scene']=='1_xyz' and
          (r['before'],r['after']) in [('seed','pose_guard'),('pose_guard','guard')]]
    indices=sorted(set(int(r['index']) for r in rows))
    if len(indices)!=19 or len(rows)!=38:
        raise ValueError('incomplete comparisons')
    a.output.mkdir(exist_ok=True,parents=True)
    movie=a.output/'xyz_trajectory.mp4'
    cmd=[ffmpeg(),'-v','error','-n','-f','rawvideo','-pix_fmt','rgb24','-s',f'{WIDTH}x{HEIGHT}',
         '-r','12','-i','-','-c:v','libx264','-threads','2','-pix_fmt','yuv420p','-crf','17',
         '-movflags','+faststart',str(movie)]
    with Popen(cmd,stdin=PIPE) as proc:
        for i in indices:
            with np.load(a.source/f'{i:04}.npz',allow_pickle=False) as data:
                for r in rows:
                    if int(r['index'])!=i:
                        continue
                    old=data[r['before']+'_mask']==2
                    new=data[r['after']+'_mask']==2
                    if (int((new&~old).sum()),int((old&~new).sum()))!=(int(r['fixed']),int(r['broken'])):
                        raise ValueError('pixel comparison mismatch')
                for mask,count in [(False,12),(True,24)]:
                    frame=compose(a,i,data,mask)
                    if i==indices[len(indices)//2] and mask:
                        frame.save(a.output/'xyz.png')
                    buf=frame.tobytes()
                    for _ in range(count):
                        proc.stdin.write(buf)
        proc.stdin.close()
        if proc.wait():
            raise RuntimeError('encoding failed')
    info=verify(movie)
    if info['frames']!=684:
        raise ValueError('video incomplete')
    print(info)


if __name__=='__main__':
    p=ArgumentParser(description=__doc__)
    for key in ('font','bold','source','output'):
        p.add_argument('--'+key,type=Path,required=True)
    p.add_argument('--table',type=Path,default=Path('results/v3b/system/pixels.csv'))
    run(p.parse_args())
