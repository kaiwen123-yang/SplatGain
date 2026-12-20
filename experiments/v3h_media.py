"""Local-only film (no raw data committed) and a public, aggregate comparison table."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from functools import lru_cache
from pathlib import Path
import csv
import math
import subprocess
import sys

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from experiments.v3e_measure import FRAMES, SECTIONS, read
from experiments.v3h_render import decode, numbers

NAVY='#0A1828'
INK='#142D40'
MUTED='#49617A'
LIGHT='#AEBCD2'
TEAL='#55E2C5'
GOLD='#FFC576'
WHITE='#F8FBFF'
RED='#FF7868'
BLUE='#68B3FF'
PALETTE=(LIGHT,'#E0E7F6',TEAL,GOLD)
METHODS=('live','rich8','go_shared')
NAMES=('实拍 RGB-D','自研原版  ·  v3f','修正轨重建  ·  v3g','GOFusion  ·  同轨')
PARTS=dict(start='起步',lap1='第一圈',lap2='第二圈',lap3='第三圈',end='收尾')
X=[32,500,968,1436]


def rows(path):
    with path.open(encoding='utf8') as f:
        return list(csv.DictReader(f))


class Painter:
    def __init__(self,fonts,canvas):
        self.im=canvas
        self.draw=ImageDraw.Draw(canvas)
        self.fonts=fonts
        self.scale=canvas.width/1920

    def text(self,x,y,string,size=25,col=WHITE,bold=False,anchor='lm',width=None):
        s=self.scale
        t=str(string)
        font=typeface(self.fonts,round(size*s),bold)
        if width and font.getlength(t)>width*s:
            size=size*width*s/font.getlength(t)
            font=typeface(self.fonts,int(size*s),bold)
        self.draw.text((round(x*s),round(y*s)),t,fill=col,font=font,anchor=anchor)

    def bar(self,x,y,w,h,col):
        self.draw.rectangle(tuple(int(v*self.scale) for v in (x,y,x+w-1,y+h-1)),fill=col)


@lru_cache(maxsize=96)
def typeface(fonts,size,bold):
    return ImageFont.truetype(str(fonts/('msyhbd.ttc' if bold else 'msyh.ttc')),size)


def table(fonts,report):
    t={r['arm']:r for r in rows(report/'maps.csv') if r['section']=='all'}
    for r in rows(report/'cross.csv'):
        if r['group']=='all':
            t[r['arm']]['cross']=r['mapped_m']
    im=Image.new('RGB',(2880,1620),'#F6F9FC')
    p=Painter(fonts,im)
    p.bar(0,0,1920,196,NAVY)
    p.text(65,41,'SPLATGAIN     /     v3h     •     三圈走廊    01',23,TEAL,True)
    p.text(1850,41,'2026.12.20     /     640 × 480     /     1,275 个留出视角',23,LIGHT,False,'rm')
    p.text(64,106,'跨圈错位减少了，局部深度误差却增大了',47,WHITE,True)
    p.text(66,164,'同一组 3,827 帧从空图重建。冻结 D5 的 96 个精修视角，比较换轨前后的全部留出图像。',25,LIGHT)
    l,r=t['original'],t['rich8']
    changes=[('跨圈错位中位数','cross','m',False),('命中深度 MAE', 'mae_cm','cm',False),
             ('10 cm 正确率','ok10_pct','个百分点',True),('全图 PSNR','psnr','dB',True)]
    for j,(label,key,unit,higher) in enumerate(changes):
        x=66+457*j
        diff=float(r[key])-float(l[key])
        p.text(x,243,label,24,MUTED)
        color='#097862' if (diff>0)==higher else '#B33C2C'
        p.text(x,296,f'{diff:+.2f}  {unit}',37,color,True)
        if j<3:
            p.bar(x+409,226,2,90,'#D3DEE8')
    p.text(65,367,'统一 gsplat 渲染    /    期望深度，不透明度阈值 0.5。跨圈错位按 411 对重访的渲染点计算。',23,INK,True)
    p.text(1850,367,'↑ 越高越好       ↓ 越低越好',22,MUTED,False,'rm')
    p.bar(62,402,1796,66,'#DDE8F1')
    p.text(85,434,'地图与相机来源',24,INK,True)
    cols=[(484,'高斯 / 万','gaussians'),(644,'跨圈 / m ↓','cross'),(810,'MAE / cm ↓','mae_cm'),
          (970,'10 cm 内 ↑','ok10_pct'),(1138,'误差 >1 m ↓','severe_hit_pct'),
          (1295,'漏面 ↓','miss_pct'),(1451,'PSNR / dB ↑','psnr'),
          (1607,'SSIM ↑','ssim'),(1765,'LPIPS ↓','lpips')]
    for x,label,key in cols:
        p.text(x,434,label,22,INK,True,'mm',161)
    names=[('live','原版 v3f · 自主恢复'),('original','原末态轨 · 自研重放'),('rich8','修正轨 v3g · 自研重建'),
           ('go_shared','修正轨 v3g · GOFusion'),('go_auto','GOFusion · 自主适配')]
    for j,(name,label) in enumerate(names):
        y=468+71*j
        p.bar(62,y,1796,71,'#DBF2EA' if j==2 else ('#F0F5F9' if j%2 else '#FFFFFF'))
        p.text(85,y+34,label,25,INK,j==2,width=361)
        for x,_,k in cols:
            value=float(t[name][k])
            if k=='gaussians':
                value/=1e4
            v=f'{value:.3f}' if k in ('ssim','lpips') else f'{value:.2f}'
            if k.endswith('_pct'):
                v+='%'
            p.text(x,y+34,v,26,'#075C51' if j==2 else INK,j==2,'mm')
    p.bar(62,823,1796,2,'#C8D6E2')
    p.text(65,864,'按 10 cm 阈值逐像素比较，换轨后新增正确 1,344 万条，转错 4,006 万条，净减少 2,661 万条。',26,INK,True)
    notes=['比较范围    深度分母为 192,565,612 个有效像素。MAE 与 >1 m 比例按命中计算，正确率与漏面率用全部有效像素。',
           '相机与缺失    修正轨两图使用相同查询相机。自研三图和同轨 GOFusion 均有 5 个缺姿态视角，计黑图与漏面。',
           '解释边界    自主组沿各自的估计轨迹回看。GOFusion 同轨组使用 3,006 个关键帧和 20 轮全局优化。没有独立真值或同资源结论。']
    for j,note in enumerate(notes):
        p.text(65,922+47*j,note,22,MUTED,width=1790)
    return im


def panel_base(fonts, *, names=NAMES, title='三圈走廊  /  同帧建图对照',
               subtitle='SplatGain   ·   3DGS     /     上排为实拍与渲染，下排为实测深度与逐像素误差'):
    p=Painter(fonts,Image.new('RGB',(1920,1080),NAVY))
    p.text(32,47,title,35,WHITE,True,width=1100)
    p.text(32,94,subtitle,22,LIGHT,width=1120)
    for k,x in enumerate(X):
        p.bar(x,132,452,4,PALETTE[k])
        p.text(x,166,names[k],26,PALETTE[k],True,width=450)
        p.text(x,553,'参考深度    近亮 / 远暗' if not k else '与实测深度比较',21,LIGHT)
    p.text(X[0],958,'有效参考范围   0.30 – 8.00 m',23,WHITE)
    p.text(X[0],993,'三组均用统一的期望深度读出',20,LIGHT)
    p.bar(32,1020,1856,1,'#33475A')
    for x,c,t in [(32,TEAL,'10 cm 内'),(241,RED,'过近'),(396,BLUE,'过远'),(563,GOLD,'漏面'),(726,'#465065','参考无效')]:
        p.bar(x,1043,18,18,c)
        p.text(x+29,1051,t,20,WHITE)
    p.text(1888,1051,'本帧读数    /    缺失相机记黑图与漏面    /    播放时长已压缩',20,LIGHT,False,'rm')
    return p.im


def box(x):
    return tuple(bytes.fromhex(x[1:]))


def frame(ref,vis,k,methods=METHODS):
    obs=read(ref/str(k),(480,640,3),'u1')
    z=read(ref/f'{k}.depth',(480,640),'<u2').astype('f')*.001
    valid=(z>=.3)&(z<=8.)
    ir=np.clip(255.-245.*(z-.3)/7.7,0,255).astype('u1')
    dep=cv2.applyColorMap(ir,cv2.COLORMAP_CIVIDIS)[:,:,::-1].copy()
    dep[~valid]=box('#202A3C')
    panels=[(obs,dep)]
    for arm in methods:
        rgb,d=decode(vis/arm,k)
        dist=d-z
        index=np.where(~valid,0,np.where(d<=0,4,np.where(dist<-.1,2,np.where(dist>.1,3,1))))
        color=np.asarray([box(a) for a in ('#202A3C',TEAL,RED,BLUE,GOLD)],dtype='u1')[index]
        panels.append((rgb,color))
    # The recorded camera is mounted upside down. Rotate for display only.
    return [(cv2.flip(cv2.resize(a,(452,339),interpolation=cv2.INTER_AREA),-1),
             cv2.flip(cv2.resize(b,(452,339),interpolation=cv2.INTER_NEAREST),-1)) for a,b in panels]


def compose(base,panels,fonts,stats,n,stamp,methods=METHODS,*,frames=FRAMES):
    p=Painter(fonts,base.copy())
    k=frames[n]
    part=next(PARTS[tag] for tag,lo,hi in SECTIONS[1:] if lo<=k<hi)
    p.text(1888,43,f'{part}     /     实录 {int(stamp)//60:02}:{stamp%60:04.1f}     /     原编号 {k:05}',26,WHITE,True,'rm')
    p.bar(1204,85,684,7,'#395163')
    p.bar(1204,85,max(1,round(684*(n+1)/len(frames))),7,TEAL)
    for j,(a,b) in enumerate(panels):
        x=X[j]
        p.im.paste(Image.fromarray(a),(x,192))
        p.im.paste(Image.fromarray(b),(x,577))
        if not j:
            continue
        r=stats[methods[j-1]][n]
        if int(r['index'])!=k:
            raise ValueError('video desynchronization')
        valid=int(r['valid'])
        sse=float(r['sse'])
        psnr=10*math.log10(255**2*float(r['channels'])/sse)
        p.text(x+450,554,f"PSNR  {psnr:.2f} dB",21,WHITE,False,'rm')
        p.text(x,954,f"10 cm 内   {100*int(r['ok10'])/valid:.1f}%",26,PALETTE[j],True)
        mae=100*float(r['abs_m'])/int(r['hit']) if int(r['hit']) else None
        if mae is None:
            p.text(x+226,355,'该时刻缺少相机位姿',22,WHITE,True,'mm')
        p.text(x,992,('命中 MAE   —' if mae is None else f'命中 MAE   {mae:.1f} cm')+
               f"       漏面  {100*int(r['miss'])/valid:.2f}%",20,LIGHT)
    return p.im


def overview(fonts,root,graph,external):
    p=Painter(fonts,Image.new('RGB',(1920,1080),NAVY))
    p.text(44,56,'同一条走廊，三次经过',44,WHITE,True)
    p.text(44,123,'高斯中心的平面投影与估计轨迹   /   同一比例尺    ·    轨迹未使用独立真值',25,LIGHT)
    paths=[np.load(graph/x)['poses'][:,:3,3] for x in ('graph/recent_none.npz','sample_graph/rich8_warm.npz')]
    basis=np.linalg.svd(paths[1]-paths[1].mean(0),full_matrices=False)[2][:2].T
    paths=[x@basis for x in paths]
    scale=min(514/max(np.ptp(x,axis=0)[0] for x in paths),395/max(np.ptp(x,axis=0)[1] for x in paths))
    for j,(path,name) in enumerate([(root/'original/D5.ply','自研  /  原末态轨重放'),
                                    (root/'rich8/D5.ply','自研  /  v3g 修正轨'),
                                    (external,'GOFusion  /  v3g 修正轨')]):
        pos=paths[min(j,1)]
        center=(pos.max(0)+pos.min(0))*.5
        origin=np.array([291.,238.])-center*scale
        points=numbers(path)
        img=np.zeros((476,582),'f')
        for k in range(0,len(points),250000):
            x,y=np.floor((points[k:k+250000,:3]@basis)*scale+origin).astype(int).T
            valid=(x>=0)&(x<582)&(y>=0)&(y<476)
            np.add.at(img,(y[valid],x[valid]),1.)
        t=np.clip(np.log1p(img)/np.log(1+np.percentile(img[img>0],99.8)),0,1)
        bg=np.array([16.,35.,53.])
        im=(bg+t[...,None]*np.array([185.,180.,185.])).astype('u1')
        lines=np.rint(pos*scale+origin).astype('i4')
        cv2.polylines(im,[lines],False,box(PALETTE[j+1]),2,cv2.LINE_AA)
        cv2.circle(im,tuple(lines[0]),6,box('#FFFFFF'),-1,cv2.LINE_AA)
        cv2.circle(im,tuple(lines[-1]),5,box(RED),-1,cv2.LINE_AA)
        x=44+j*620
        p.text(x,212,name,28,PALETTE[j+1],True)
        p.im.paste(Image.fromarray(im),(x,247))
        p.bar(x,760,int(10*scale),4,LIGHT)
        p.text(x+int(10*scale)+11,762,'10 m',20,LIGHT)
        p.text(x+580,761,f'{len(points)/1e4:.1f} 万个高斯',22,WHITE,False,'rm')
    p.text(44,855,'两次重访同一特征，地图渲染点的错位中位数从 18.57 m 缩短至 0.90 m。',33,WHITE,True)
    p.text(44,921,'接下来逐帧比较实拍、原版自主地图、修正轨重建，以及共享修正轨的 GOFusion。',26,LIGHT)
    p.text(44,992,'白点为起点，红点为终点。各图按轨迹中心平移，密度亮度分别归一化。',22,LIGHT)
    return p.im


def run(a):
    import imageio_ffmpeg
    cv2.setNumThreads(1)
    a.dest.mkdir(parents=True,exist_ok=True)
    end=table(a.fonts,a.report)
    end.save(a.dest/'comparison.png')
    end=end.resize((1920,1080),Image.Resampling.LANCZOS)
    front=overview(a.fonts,a.dest.parent,a.graph,a.external)
    front.save(a.dest/'overview.png')
    base=panel_base(a.fonts)
    stats={arm:rows(a.vis/arm/'scores.csv') for arm in METHODS}
    times=np.load(a.times)
    if a.preview:
        for n in (191,431,549,931,1274):
            compose(base,frame(a.ref,a.vis,FRAMES[n]),a.fonts,stats,n,times[FRAMES[n]]).save(a.dest/f'check{n}.jpg',quality=92)
        return
    temp=a.dest/'encoding.mp4'
    final=a.dest/'SplatGain_v3h_three_laps.mp4'
    if temp.exists() or final.exists():
        raise FileExistsError('choose a new destination')
    cmd=[imageio_ffmpeg.get_ffmpeg_exe(),'-loglevel','error','-f','rawvideo','-s','1920x1080',
         '-pix_fmt','rgb24','-r','15','-i','-','-an','-c:v','libx264','-threads','6','-preset','fast',
         '-crf','17','-pix_fmt','yuv420p','-movflags','+faststart',str(temp)]
    with subprocess.Popen(cmd,stdin=subprocess.PIPE) as proc, ThreadPoolExecutor(3) as pool:
        b=front.tobytes()
        for _ in range(105):
            proc.stdin.write(b)
        for k in range(0,len(FRAMES),9):
            for n,panels in enumerate(pool.map(lambda q:frame(a.ref,a.vis,q),FRAMES[k:k+9]),k):
                im=compose(base,panels,a.fonts,stats,n,times[FRAMES[n]])
                proc.stdin.write(im.tobytes())
            if k%90==0:
                print('encoded',k,flush=True)
        b=end.tobytes()
        for _ in range(180):
            proc.stdin.write(b)
        proc.stdin.close()
        if proc.wait()!=0:
            raise RuntimeError('encoding failed')
    temp.replace(final)
    print('complete',final.stat().st_size,flush=True)


if __name__=='__main__':
    ap=argparse.ArgumentParser(description=__doc__)
    for name in ('report','vis','ref','fonts','graph','external','times','dest'):
        ap.add_argument(name,type=Path)
    ap.add_argument('--preview',action='store_true')
    run(ap.parse_args())
