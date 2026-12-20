"""Private film from actual paired frames. One public aggregate table (no images or poses)."""
from argparse import ArgumentParser
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import subprocess
import numpy as np
import cv2
from PIL import Image
from experiments.v3j_protocol import lap,queries
from experiments.v3h_media import (Painter,rows,box,panel_base,compose,frame,
    WHITE,TEAL,GOLD,LIGHT,INK,NAVY,MUTED)

ARMS=('joint','split','go')
NAMES=('实拍   /   RGB-D','v3j   /   原联合更新','v3k   /   位置与动作分离','GOFusion   /   同轨')
STAGES={'A':'old','B':'correct','C':'verify'}
TITLE={'A':'旧版独立轨迹','B':'重力对齐与接续闭环','C':'同一地图，追加定位复核'}
LABEL={'joint':'SplatGain v3j','split':'SplatGain v3k','direct':'直接优化 · 64 处','mlp':'MLP · 64 处','go':'GOFusion'}


def plate(fonts,root,letter):
    p=Painter(fonts,Image.new('RGB',(1920,1080),NAVY))
    p.text(54,58,'SPLATGAIN     /     v3k         ·         三折走廊实验',24,TEAL,True)
    p.text(54,143,letter+'    '+TITLE[letter],46,WHITE,True)
    p.text(54,226,{'A':'每次保留两圈建图，排除的一圈只用于定位和评测。这一章使用 v3j 的相机。',
                    'B':'用惯性和墙面方向抑制共同漂移。只加入通过多帧检查的相对运动，不假设起点和终点重合。',
                    'C':'不改变建图结果。查询前的传感器帧与四个地图来源配准，三套方法共用复核后的相机。'}[letter],25,LIGHT)
    for j in range(3):
        n=j+1
        r=root/str(n)
        with np.load(r/'track.npz') as z:
            ids=z['ids']
            xyz=z['poses'][:,:3,3]
        xy=xyz@np.linalg.svd(xyz-xyz.mean(0),full_matrices=False)[2][:2].T
        center=(xy.max(0)+xy.min(0))/2
        scale=min(505/np.ptp(xy[:,0]),333/np.ptp(xy[:,1]))
        q=np.rint((xy-center)*scale+[285.,200.]).astype('i4')
        x=52+617*j
        p.text(x,310,f'留出第 {n} 圈',28,TEAL,True)
        p.text(x+570,311,f'{len(queries(n))} 个视角',22,LIGHT,False,'rm')
        panel=np.full((400,570,3),box('#142D43'),'u1')
        markers=[]
        for k,color in zip([i for i in (1,2,3) if i!=n],(TEAL,GOLD),strict=True):
            mask=np.array([lap(i)==k for i in ids])
            pts=q[mask]
            cv2.polylines(panel,[pts],False,box(color),3,cv2.LINE_AA)
            cv2.circle(panel,tuple(pts[0]),7,box(color),-1,cv2.LINE_AA)
            cv2.circle(panel,tuple(pts[-1]),10,box(color),2,cv2.LINE_AA)
            path=xyz[mask]
            markers.append(f'第{k}圈  {np.linalg.norm(path[-1]-path[0]):.2f} m')
        cv2.line(panel,(24,373),(24+int(round(10*scale)),373),box(WHITE),3)
        p.im.paste(Image.fromarray(panel),(x,350))
        p.text(x+36+10*scale,724,'10 m',16,WHITE)
        p.text(x,804,'起止距离     '+'    /    '.join(markers),22,LIGHT,True,width=568)
    p.text(54,892,'圆点是每段起点，圆环是终点。距离只描述估计轨迹，不能代替真实定位误差。',24,WHITE,True)
    p.text(54,973,'上排为实拍与渲染，下排为深度误差。三折共 1,158 个视角，缺失相机计黑图和漏面。',23,LIGHT)
    return p.im


def video_frames(fonts,directory,ref,times,letter,n):
    stats={k:rows(directory/k/'scores.csv') for k in ARMS}
    header=panel_base(fonts,names=NAMES,title=letter+'    '+TITLE[letter]+f'   /   留出第 {n} 圈',
        subtitle='同组同帧    ·    上排为实拍与三种建图结果    /    下排为实测深度与逐像素误差')
    ids=queries(n)
    with ThreadPoolExecutor(3) as workers:
        for start in range(0,len(ids),12):
            part=workers.map(lambda k:frame(ref,directory,k,ARMS),ids[start:start+12])
            for j,images in enumerate(part,start):
                yield compose(header,images,fonts,stats,j,times[ids[j]],ARMS,frames=ids)


def table(fonts,report,learning):
    data={(r['protocol'],r['arm']):r for r in rows(report)}
    train={(r['arm'],r['readout']):r for r in rows(learning)}
    if len(data)!=15:raise ValueError('three complete conditions expected')
    p=Painter(fonts,Image.new('RGB',(3200,1800),'#F3F7FA'))
    p.bar(0,0,1920,112,NAVY)
    p.text(46,28,'SPLATGAIN    /    v3k     •     2026.12.20',19,TEAL,True)
    p.text(46,77,'三圈走廊的闭环与几何质量',37,WHITE,True)
    p.text(1870,36,'逐圈留出    /    1,158 个视角    /    182,225,898 个有效深度',21,WHITE,False,'rm')
    p.text(1870,80,'前三圈和合并误差为命中深度 MAE（cm）    ·    高斯总数含补色层',20,LIGHT,False,'rm')
    columns=[(354,'第一圈 ↓','lap1'),(492,'第二圈 ↓','lap2'),(630,'第三圈 ↓','lap3'),(778,'合并 ↓','mae_cm'),
             (930,'10 cm 内 ↑','ok10_pct'),(1090,'漏面 ↓','miss_pct'),(1244,'边缘 ↑','edge10_pct'),
             (1405,'PSNR / dB ↑','psnr'),(1555,'SSIM ↑','ssim'),(1675,'LPIPS ↓','lpips'),(1810,'万点','points')]
    p.bar(40,125,1840,42,'#DCE6EF')
    p.text(60,146,'建图方法',20,INK,True)
    for x,key,_ in columns:p.text(x,146,key,20,INK,True,'mm',138)
    y=167
    for letter,protocol in STAGES.items():
        r=data[protocol,'split']
        p.bar(40,y,1840,37,'#27425B')
        p.text(59,y+18,letter+'    '+TITLE[letter],20,WHITE,True)
        text={'A':'构图段起止距离 17.88–22.61 m','B':'构图段起止距离 1.56–2.89 m','C':'仅用查询前传感器复核   /   后验探索'}[letter]
        p.text(1853,y+18,text+f"     ·     缺定位 {r['missing']} 帧",19,LIGHT,False,'rm')
        y+=37
        for j,arm in enumerate(('joint','go','direct','mlp','split')):
            r=data[protocol,arm]
            focus=arm=='split'
            fg='#005B51' if focus else INK
            p.bar(40,y,1840,32,'#D5F2EB' if focus else ('#E8EFF4' if j%2 else WHITE))
            p.text(59,y+16,LABEL[arm],19,fg,focus,width=240)
            for x,_,key in columns:
                v=float(r[key])
                text=f'{v:.3f}' if key in ('ssim','lpips','mae_cm') else (f'{v/1.e4:.1f}' if key=='points' else f'{v:.2f}')
                if key.endswith('_pct'):text+='%'
                p.text(x,y+16,text,20,fg,focus,'mm',133)
            y+=32
    p.bar(40,771,1840,43,NAVY)
    p.text(59,792,'D    TUM 四段持续写图    /    每次 204 个候选，实际编辑 64 处',21,WHITE,True)
    p.text(1851,792,'原始和限幅读出分别计量    ·    场景和种子等权',19,LIGHT,False,'rm')
    cols=[(454,'原始 MAE ↓','mae_cm','raw'),(702,'限幅 MAE ↓','mae_cm','bounded'),
         (945,'原始 10 cm 内 ↑','ok10_pct','raw'),(1181,'限幅 10 cm 内 ↑','ok10_pct','bounded'),
         (1430,'原始 PSNR ↑','psnr','raw'),(1695,'限幅 PSNR ↑','psnr','bounded')]
    p.text(59,833,'模型 / 监督时距',19,INK,True)
    for x,h,_,_ in cols:p.text(x,833,h,19,INK,True,'mm',221)
    for j,(a,name) in enumerate([('direct','直接规则'),('mlp','分离 MLP'),('one','一步 Transformer'),('split','多步 Transformer')]):
        y=850+31*j
        p.bar(40,y,1840,31,'#D5F2EB' if j==3 else (WHITE if j%2 else '#E8EFF4'))
        p.text(59,y+15,name,19,INK,j==3)
        for x,h,key,mode in cols:
            v=float(train[a,mode][key])
            p.text(x,y+15,(f'{v:.3f}%' if key.endswith('_pct') else f'{v:.4f}'),19,INK,j==3,'mm')
    p.text(43,1003,'绿色标出本轮主模型。A–C 的相机在各组内一致，边缘按 10 cm 统计，漏面计入正确率分母。D 组误差单位为 cm，PSNR 为 dB。',19,INK,True)
    p.text(43,1045,'走廊模型使用种子 11。D 组学习模型各 3 个种子，直接规则确定。两项实验都是开发验证，单场地无独立定位真值，未配平算时、显存或功耗。',18,MUTED)
    return p.im


def main(a):
    import imageio_ffmpeg
    cv2.setNumThreads(1)
    ff=imageio_ffmpeg.get_ffmpeg_exe()
    a.out.mkdir(exist_ok=True,parents=True)
    if a.mode=='join':
        index=a.out/'index.txt'
        index.write_text(''.join(f"file '{part}.mp4'\n" for part in ('A','B','C','end')))
        subprocess.run([ff,'-v','error','-f','concat','-safe','0','-i',str(index),'-c','copy',
                        '-movflags','+faststart',str(a.out/'SplatGain_v3k.mp4')],check=True)
        return
    if a.mode in ('end','table'):
        sheet=table(a.fonts,a.summary,a.learning)
        sheet.save(a.out/'comparison.png')
        if a.mode=='table':return
        still=sheet.resize((1920,1080),Image.Resampling.LANCZOS)
    else:
        letter='A' if a.mode=='preview' else a.mode
        group=a.old if letter=='A' else a.new
        still=plate(a.fonts,group,letter)
        if a.mode=='preview':
            still.save(a.out/'A.png')
            plate(a.fonts,a.new,'B').save(a.out/'B.png')
            next(video_frames(a.fonts,a.vis/'old/1/vis',a.ref,np.load(a.times),'A',1)).save(a.out/'sample.png')
            return
    output=a.out/(a.mode+'.mp4')
    tmp=a.out/(a.mode+'.partial.mp4')
    cmd=[ff,'-loglevel','error','-f','rawvideo','-s','1920x1080','-pix_fmt','rgb24','-r','15',
         '-i','-','-an','-c:v','libx264','-threads','5','-preset','fast','-crf','17',
         '-pix_fmt','yuv420p','-movflags','+faststart',str(tmp)]
    with subprocess.Popen(cmd,stdin=subprocess.PIPE) as process:
        image=still.tobytes()
        for _ in range(300 if a.mode=='end' else 120):process.stdin.write(image)
        if a.mode!='end':
            times=np.load(a.times)
            for n in (1,2,3):
                d=a.vis/STAGES[a.mode]/str(n)/'vis'
                for j,v in enumerate(video_frames(a.fonts,d,a.ref,times,a.mode,n)):
                    process.stdin.write(v.tobytes())
                    if j%100==0:print(a.mode,n,j,flush=True)
        process.stdin.close()
        if process.wait():raise RuntimeError('encoding failed')
    tmp.replace(output)


if __name__=='__main__':
    p=ArgumentParser(description=__doc__)
    p.add_argument('mode',choices=['A','B','C','end','preview','join','table'])
    for k in ('fonts','old','new','vis','ref','times','summary','learning','out'):p.add_argument(k,type=Path)
    main(p.parse_args())
