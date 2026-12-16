"""Local visualization of the frozen desk2 intervention with explicit failure labels."""
from argparse import ArgumentParser
from pathlib import Path
from subprocess import Popen,PIPE

import numpy as np
from PIL import Image
from experiments.v3_explain_video import panel,read,WIDTH,HEIGHT,AQUA,MUTED,WHITE,GOLD,RED,BLUE
from experiments.v3_video_compare import ffmpeg,verify

NAMES=[('base','原融合'),('direct','直接提交优化'),('review','历史观测复核')]


def compose(a,i,data,rows,mask):
    im,pen,put=panel(a,f'TUM    /    fr1/desk2      ·      视角 {i:04d}     ·     固定恢复轨迹 R5')
    put(40,116,'蓝色是比实测远了 10 厘米以上的区域' if mask else '同一个视角，直接改图和复核后改图的区别',35,WHITE,True)
    if mask:
        for x,c,text in [(800,BLUE,'过远'),(980,RED,'过近'),(1160,GOLD,'漏面')]:
            pen.rounded_rectangle((x,103,x+25,128),4,fill=c)
            put(x+36,116,text,24)
    for j,(k,title) in enumerate([('rgb','相机实拍')]+NAMES):
        x=32+j*349
        put(x,187,title,28,AQUA if j==3 else WHITE,True)
        if j and mask:
            gray=np.asarray(Image.fromarray(data['rgb']).convert('L'))
            img=np.repeat((gray*.7+32).astype('uint8')[...,None],3,axis=-1)
            codes=data[k+'_mask']
            img[codes==0]=(28,42,53)
            img[codes==1]=(255,209,109)
            img[codes==3]=(255,92,89)
            img[codes==4]=(103,173,255)
        else:
            img=data[k]
        im.paste(Image.fromarray(img).resize((328,246),Image.Resampling.LANCZOS),(x,224))
        if j:
            r=rows[i,k]
            n=int(r['valid'])
            for h,v in enumerate([100*int(r['far'])/n,100*int(r['ok2'])/n,100*int(r['miss'])/n]):
                put(x,524+h*60,f'{v:.2f}%',33,AQUA if j==3 else WHITE,True)
        else:
            for h,text in enumerate(['过远率 ↓','2 厘米内正确率 ↑','漏面率 ↓']):
                put(x,524+h*60,text,24,MUTED)
    pen.line((34,690,1405,690),fill='#345060',width=2)
    put(35,723,'全段 15 个视角的过远率      原融合 11.83%      直接提交 60.10%      历史复核 11.81%',24,GOLD,True)
    put(35,773,'上方为单帧读数。复核阻止了大量错误写入，但平均深度误差并未优于原融合。此处不含学习网络。',21,MUTED)
    return im


def run(a):
    rows={(int(r['index']),r['arm']):r for r in read(a.table) if r['case']=='desk2_R5'
          and r['clock']=='end' and r['renderer']=='bounded'}
    indices=sorted(set(i for i,k in rows))
    if len(indices)!=15:
        raise ValueError('expect every held view')
    a.output.mkdir(exist_ok=True,parents=True)
    movie=a.output/'desk2_review.mp4'
    cmd=[ffmpeg(), '-v','error','-n','-f','rawvideo','-pix_fmt','rgb24','-s',f'{WIDTH}x{HEIGHT}',
         '-r','12','-i','-','-c:v','libx264','-threads','2','-pix_fmt','yuv420p','-crf','17',
         '-movflags','+faststart',str(movie)]
    with Popen(cmd,stdin=PIPE) as proc:
        for i in indices:
            with np.load(a.source/f'{i:04}.npz',allow_pickle=False) as data:
                for name,_ in NAMES:
                    for c,key in enumerate(['miss','ok10','near','far'],1):
                        if (data[name+'_mask']==c).sum()!=int(rows[i,name][key]):
                            raise ValueError('input overlay mismatch')
                for flag,count in [(False,12),(True,24)]:
                    frame=compose(a,i,data,rows,flag)
                    if i==indices[len(indices)//2] and flag:
                        frame.save(a.output/'desk2.png')
                    buf=frame.tobytes()
                    for _ in range(count):
                        proc.stdin.write(buf)
        proc.stdin.close()
        if proc.wait():
            raise RuntimeError('video encoding failed')
    receipt=verify(movie)
    if receipt['frames']!=540:
        raise ValueError('length mismatch')
    print(receipt)


if __name__=='__main__':
    p=ArgumentParser(description=__doc__)
    for key in ['font','bold','source','output']:
        p.add_argument('--'+key,type=Path,required=True)
    p.add_argument('--table',type=Path,default=Path('results/v3b/map/live/scores.csv'))
    run(p.parse_args())
