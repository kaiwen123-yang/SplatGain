"""One local two-protocol comparison with all 1,158 queries per chapter and an aggregate table."""
from argparse import ArgumentParser
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import subprocess
import cv2
import numpy as np
from PIL import Image
from experiments.v3h_media import (Painter,rows,panel_base,compose,frame,NAVY,LIGHT,WHITE,TEAL,
                                   GOLD,INK,MUTED,box)
from experiments.v3j_protocol import queries,lap

METHODS=('evidence','joint','go')
NAMES=('实拍   /   RGB-D','v3i   /   原联合模型','v3j   /   跨圈联合更新','GOFusion   /   同轨')
ARMS=['evidence','go','physical','constant','local','fixed_pose','joint',
      'numeric','checked_numeric','checked_joint','small_direct','small_joint','consensus','view_attention']
DISPLAY={'evidence':'v3i  ·  原联合模型','go':'GOFusion','physical':'v3j  ·  物理直接融合',
         'numeric':'逐点直接优化','constant':'共享常量校准','local':'关闭跨块注意力',
         'fixed_pose':'冻结刚体修订','joint':'v3j  ·  联合更新','checked_numeric':'直接优化 + 复核',
         'checked_joint':'联合更新 + 复核','small_direct':'限点 · 物理直接融合','small_joint':'限点 · 联合更新',
         'consensus':'读图 · 八视角直接加权','view_attention':'读图 · 八视角注意力'}
FOLDS=[queries(k) for k in (1,2,3)]
FRAMES=sum(FOLDS,[])
STAGES=('A','B')


def table(fonts,path):
    values={(r['protocol'],r['arm']):r for r in rows(path)}
    im=Image.new('RGB',(3200,1800),'#F5F8FC')
    p=Painter(fonts,im)
    p.bar(0,0,1920,123,NAVY)
    p.text(48,28,'SPLATGAIN    /    v3j      •      2026.12.20',19,TEAL,True)
    p.text(48,80,'留出一整圈后，另外两圈建出的地图有多准？',38,WHITE,True)
    p.text(1870,36,'三折轮换    /    每组 1,158 个视角',23,LIGHT,False,'rm')
    p.text(1870,83,'182,225,898 个有效参考深度    ·    640 × 480',21,LIGHT,False,'rm')
    columns=[(435,'第一圈 ↓','lap1'),(567,'第二圈 ↓','lap2'),(699,'第三圈 ↓','lap3'),
             (841,'合并 MAE ↓','mae_cm'),(995,'10 cm 内 ↑','ok10_pct'),(1145,'漏面 ↓','miss_pct'),
             (1280,'边缘 ↑','edge10_pct'),(1415,'PSNR ↑','psnr'),(1531,'SSIM ↑','ssim'),
             (1651,'LPIPS ↓','lpips'),(1800,'总点数 / 万','points')]
    p.bar(44,144,1832,54,'#DFE9F2')
    p.text(66,170,'建图方法和消融',22,INK,True)
    for x,label,_ in columns:
        p.text(x,170,label,21,INK,True,'mm',137)
    y=198
    for code,arms,title in [('A',ARMS,'A    三种方法共用 v3i 的估计轨迹    /    只隔离建图输入'),
                            ('B',['evidence','go','physical','joint'],'B    用另两圈独立估姿和建图    /    冻结构图相机后再定位目标圈')]:
        p.bar(44,y,1832,45,'#24435F')
        p.text(66,y+22,title,21,WHITE,True)
        r=values[code,'joint']
        p.text(1851,y+22,f"相机缺失 {r['missing']} 帧    ·    计黑图和漏面",19,WHITE,False,'rm')
        y+=45
        for j,a in enumerate(arms):
            r=values[code,a]
            focus=a=='joint'
            fg='#005B51' if focus else INK
            p.bar(44,y,1832,33,'#D2F1E9' if focus else ('#E8EFF6' if j%2 else '#FFFFFF'))
            p.text(66,y+16,DISPLAY[a],20,fg,focus,width=288)
            for x,_,key in columns:
                z=float(r[key])
                s=f'{z:.3f}' if key in ('ssim','lpips') else (f'{z/1.e4:.1f}' if key=='points' else f'{z:.2f}')
                if key.endswith('_pct'):
                    s+='%'
                p.text(x,y+16,s,21,fg,focus,'mm',124)
            y+=33
    p.bar(44,y,1832,2,'#B4C6D7')
    p.text(47,911,'前三列和合并 MAE 均为命中深度误差（cm）。10 cm 正确率和边缘正确率包含漏面。PSNR 单位为 dB。',21,INK,True)
    p.text(47,942,'每折只允许另外两圈的写图帧，分别为 2,280、2,358、2,310 次。按像素汇总几何与 PSNR，SSIM、LPIPS 按帧平均。',20,MUTED)
    p.text(47,984,'总点数按三张末图平均，含只补颜色的高斯。自研方法分层渲染，GOFusion 渲染静态图。相机和评分相同，算时与能耗未配平。',20,MUTED)
    p.text(47,1026,'绿色行为预先指定的联合组。A 组绿色行以下为追加探索，八视角实验只改读图。单一开发场地，无独立真值。',20,MUTED)
    return im


def plate(fonts,base,part):
    p=Painter(fonts,Image.new('RGB',(1920,1080),NAVY))
    p.text(52,60,'SPLATGAIN   /   v3j       •       三圈走廊       /       整圈留出',23,TEAL,True)
    p.text(52,145,'A    只用另外两圈的 RGB-D 建图' if part=='A' else 'B    建图轨迹也从另外两圈重新估计',46,WHITE,True)
    p.text(52,222,'三种方法共用全程估计的相机，检查几何和画质。' if part=='A' else
           '每圈独立启动里程计。构图相机固定后，目标圈传感器只用于定位。',26,LIGHT)
    for j,frames in enumerate(FOLDS):
        root=base/'splits'/str(j+1)
        with np.load(root/'track.npz') as z:
            ids=z['ids']
            P=z['poses'][:,:3,3]
        basis=np.linalg.svd(P-P.mean(0),full_matrices=False)[2][:2].T
        uv=P@basis
        s=min(506/np.ptp(uv[:,0]),332/np.ptp(uv[:,1]))
        uv=(uv-(uv.max(0)+uv.min(0))/2)*s+[285,204]
        x=52+617*j
        p.text(x,312,f'留出第 {j+1} 圈',28,TEAL,True)
        p.text(x+570,313,f'{len(frames)} 个视角',22,LIGHT,False,'rm')
        canvas=np.full((408,570,3),box('#142C40'),'u1')
        boundaries=np.flatnonzero(np.diff([lap(i) for i in ids]))+1
        for col,ix in zip((TEAL,GOLD),np.split(uv,boundaries),strict=True):
            cv2.polylines(canvas,[np.rint(ix).astype('i4')],False,box(col),3,cv2.LINE_AA)
        p.im.paste(Image.fromarray(canvas),(x,354))
        p.text(x,810,f"建图用第 {'、'.join(str(k) for k in (1,2,3) if k!=j+1)} 圈    /    {len(ids):,} 次写入",22,LIGHT)
    p.text(52,893,'青色和金色分别标出保留的两圈。各折独立投影，上图省略目标圈。',24,WHITE,True)
    p.text(52,971,'上排为实拍和渲染，下排为深度对照。所有方法用同一批相机，未删除失败视角。',23,LIGHT)
    return p.im


def panel_data(fonts,base,ref,times,part,n):
    vis=base/str(n)/'vis'
    stats={a:rows(vis/a/'scores.csv') for a in METHODS}
    text='A    共用全程轨迹' if part=='A' else 'B    构图与定位分离'
    header=panel_base(fonts,names=NAMES,title=text+'    /    留出第 '+str(n)+' 圈',
          subtitle='其余两圈建图    ·    上排为同帧 RGB    /    下排为实测深度和逐像素误差')
    label=FOLDS[n-1]
    with ThreadPoolExecutor(3) as pool:
        for start in range(0,len(label),9):
            images=pool.map(lambda k:frame(ref,vis,k,METHODS),label[start:start+9])
            for i,view in enumerate(images,start):
                yield compose(header,view,fonts,stats,i,times[label[i]],METHODS,frames=label)


if __name__=='__main__':
    p=ArgumentParser(description=__doc__)
    p.add_argument('mode',choices=['A','B','join','end','table','preview'])
    for k in ('fonts','base','ref','times','summary','out'):
        p.add_argument(k,type=Path)
    a=p.parse_args()
    import imageio_ffmpeg
    cv2.setNumThreads(1)
    a.out.mkdir(exist_ok=True,parents=True)
    ff=imageio_ffmpeg.get_ffmpeg_exe()
    if a.mode in ('end','table'):
        chart=table(a.fonts,a.summary)
        chart.save(a.out/'comparison.png')
        if a.mode=='table':
            raise SystemExit()
    if a.mode=='preview':
        plate(a.fonts,a.base,'A').save(a.out/'intro.png')
        next(panel_data(a.fonts,a.base,a.ref,np.load(a.times),'A',1)).save(a.out/'view.png')
        raise SystemExit()
    if a.mode=='join':
        listing=a.out/'index.txt'
        listing.write_text("file 'A.mp4'\nfile 'B.mp4'\nfile 'end.mp4'\n")
        subprocess.run([ff,'-v','error','-f','concat','-safe','0','-i',str(listing),'-c','copy',
            '-movflags','+faststart',str(a.out/'SplatGain_v3j.mp4')],check=True)
        raise SystemExit()
    cmd=[ff,'-loglevel','error','-f','rawvideo','-s','1920x1080','-pix_fmt','rgb24','-r','15',
         '-i','-','-an','-c:v','libx264','-threads','5','-preset','fast','-crf','17',
         '-pix_fmt','yuv420p','-movflags','+faststart',str(a.out/f'{a.mode}.mp4')]
    with subprocess.Popen(cmd,stdin=subprocess.PIPE) as proc:
        if a.mode=='end':
            still=chart.resize((1920,1080),Image.Resampling.LANCZOS).tobytes()
            for _ in range(270):
                proc.stdin.write(still)
        else:
            still=plate(a.fonts,a.base,a.mode).tobytes()
            for _ in range(120):
                proc.stdin.write(still)
            times=np.load(a.times)
            for n in (1,2,3):
                for j,im in enumerate(panel_data(a.fonts,a.base,a.ref,times,a.mode,n)):
                    proc.stdin.write(im.tobytes())
                    if not j%100:
                        print(n,j,flush=True)
        proc.stdin.close()
        if proc.wait():
            raise RuntimeError('failed encoding')
