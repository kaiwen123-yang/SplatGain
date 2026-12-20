"""Reproducible local film and public table. Each segment uses one fixed camera stream."""
from pathlib import Path
from argparse import ArgumentParser
from concurrent.futures import ThreadPoolExecutor
import json
import subprocess

import cv2
import numpy as np
from PIL import Image
from experiments.v3e_measure import FRAMES
from experiments.v3h_media import (Painter, panel_base, frame, compose, rows,
    NAVY, WHITE, INK, TEAL, GOLD, LIGHT, MUTED, box)
from experiments.v3i_revisit import summarize
from experiments.v3e_paired import save

METHODS=('rich8','evidence_rgb','go_shared')
COLS=('参考  /  实拍 RGB-D','SplatGain v3h  /  D5','SplatGain v3i  /  分层与补色','GOFusion  /  同轨')
TABLE_METHODS=('rich8','evidence_rgb','small_rgb','go_shared')
LABELS=('v3h  ·  D5','v3i  ·  分层与补色','v3i  ·  点数压缩','GOFusion')


def table(fonts,report):
    data=rows(report)
    if len(data)!=8:
        raise ValueError('incomplete display table')
    im=Image.new('RGB',(2880,1620),'#F5F8FC')
    p=Painter(fonts,im)
    p.bar(0,0,1920,173,NAVY)
    p.text(58,39,'SPLATGAIN    /    v3i                              三圈走廊     ·     2026.12.20',22,TEAL,True)
    p.text(1860,39,'3,827 次写图     /     1,275 张留出图     /     411 对重访',23,LIGHT,False,'rm')
    p.text(58,107,'三次走过同一条走廊，地图的表面和颜色有多准？',44,WHITE,True)
    p.text(58,216,'同一组内相机、观测和查询完全一致。跨组更换估计轨迹，须分开比较。',24,INK,True)
    p.text(1860,216,'↑ 越大越好         ↓ 越小越好',22,MUTED,False,'rm')
    cols=[(438,'跨圈 / m ↓','median_m'),(609,'P90 / m ↓','p90_m'),(783,'MAE / cm ↓','mae_cm'),
          (950,'10 cm 内 ↑','ok10_pct'),(1108,'漏面 ↓','miss_pct'),(1276,'PSNR / dB ↑','psnr'),
          (1440,'SSIM ↑','ssim'),(1596,'LPIPS ↓','lpips'),(1775,'总点数 / 万','millions')]
    p.bar(55,253,1810,58,'#DFE9F2')
    p.text(78,282,'版本 / 读取方式',23,INK,True)
    for x,name,_ in cols:
        p.text(x,282,name,22,INK,True,'mm',154)
    for j,t in enumerate(('A    冻结上一轮 v3g 轨迹     /     15 条长间隔约束',
                          'B    补充长间隔约束后重建     /     201 条长间隔约束')):
        y=311+j*248
        p.bar(55,y,1810,50,'#29455E')
        p.text(78,y+24,t,22,WHITE,True)
        u=data[4*j:4*j+4]
        gain=float(u[0]['mae_cm'])-float(u[1]['mae_cm'])
        rgb=float(u[1]['psnr'])-float(u[0]['psnr'])
        p.text(1840,y+24,f'v3i 相对 v3h    MAE {(-gain):+.2f} cm     PSNR {rgb:+.2f} dB',21,WHITE,False,'rm')
        for i,r in enumerate(u):
            if r['arm']!=TABLE_METHODS[i]:
                raise ValueError('method order changed')
            top=y+50+49*i
            p.bar(55,top,1810,49,'#D9F2EC' if i==1 else ('#E9EFF4' if i==2 else '#FFFFFF'))
            fg='#005D52' if i==1 else INK
            p.text(78,top+24,LABELS[i],23,fg,i==1,width=260)
            for x,name,key in cols:
                if key=='millions':
                    v=f"{float(r['total_points'])/1.e4:.1f}"
                else:
                    v=f"{float(r[key]):.3f}" if key in ('median_m','p90_m','lpips','ssim') else f"{float(r[key]):.2f}"
                    if key.endswith('_pct'):
                        v+='%'
                p.text(x,top+24,v,24,fg,i==1,'mm',150)
    p.bar(55,808,1810,2,'#B6CBDA')
    p.text(58,851,'跨圈指标衡量两次重访渲染点的三维错位。局部深度按命中像素计算，10 cm 正确率包含漏面。',24,INK,True,width=1800)
    for j,s in enumerate([
        '口径    每组 192,565,612 个有效深度。5 个相机缺失视角均计黑图和漏面。统一 gsplat，归一化深度，不透明度阈值 0.5。',
        '表示    v3i 由估计位姿选择高斯组。总点数含只补颜色的高斯，完整 / 压缩各含 311.6 / 38.9 万个。直接渲染静态合图结果不同。',
        '限制    A 组抽测 319 个视角，排除前后 32 帧的来源后 MAE 从 28.46 升至 97.34 cm。单场地、无独立真值、未匹配算时。']):
        p.text(58,913+53*j,s,21,MUTED,width=1800)
    return im


def path_plate(fonts,paths,after=False):
    p=Painter(fonts,Image.new('RGB',(1920,1080),NAVY))
    p.text(53,56,'SPLATGAIN   /   三圈走廊     •     位姿修订与多来源建图',25,TEAL,True)
    p.text(53,145,'每次经过同一面墙，观测能否汇入同一个表面？' if not after else
           '第二轮重新估计全轨迹，再让三套方法从空图建图',44,WHITE,True)
    p.text(53,221,'相机中心的平面投影    /    同一比例尺     ·     三种颜色代表三圈     ·     只使用非查询传感器估姿',25,LIGHT)
    traces=[]
    for f in paths:
        with np.load(f) as d:
            traces.append((d['ids'],d['poses'][:,:3,3]))
    ref=traces[0][1]
    P=np.linalg.svd(ref-ref.mean(0),full_matrices=False)[2][:2].T
    groups=[(304,3488),(3488,6464),(6464,9568)]
    for j,(ids,X) in enumerate(traces):
        xy=X@P
        s=13.8
        pt=(xy-(xy.max(0)+xy.min(0))*.5)*s+[429.,223.]
        canvas=np.zeros((445,858,3),'u1')
        canvas[:]=box('#142C40')
        for x in range(0,858,69):
            cv2.line(canvas,(x,0),(x,445),box('#203A50'))
        for y in range(0,445,69):
            cv2.line(canvas,(0,y),(858,y),box('#203A50'))
        for (lo,hi),color in zip(groups,(TEAL,GOLD,'#B99FFF')):
            q=pt[(ids>=lo)&(ids<hi)]
            cv2.polylines(canvas,[np.rint(q).astype('i4')],False,box(color),3,cv2.LINE_AA)
        x=53+j*929
        p.text(x,304,('A    上轮冻结轨迹    /    15 条长边','B    再次修订轨迹    /    201 条长边')[j],
               27,TEAL if j==after else WHITE,True)
        p.im.paste(Image.fromarray(canvas),(x,350))
        p.bar(x,833,138,4,WHITE)
        p.text(x+154,834,'10 m',20,LIGHT)
        p.text(x+858,834,('实测点跨圈错位中位数    0.952 m','实测点跨圈错位中位数    0.239 m')[j],
               23,WHITE,True,'rm')
    p.text(54,925,'下一个片段   /   '+('B   新轨迹上逐帧重放' if after else 'A   旧轨迹上隔离建图算法差异'),31,TEAL,True)
    p.text(54,995,'三套方法均用 3,827 个写图时刻。下方误差图只按实测深度评分，未观测到的位置不计入深度精度。',23,LIGHT)
    return p.im


def paired_report(cache,vis1,vis2,view1,view2,out):
    pairs=np.load(cache[0]/'points.npy')
    tables={}
    for j,d in enumerate(cache):
        if not np.array_equal(pairs,np.load(d/'points.npy')):
            raise ValueError('unmatched revisit points')
        for m in TABLE_METHODS:
            tables[f'{j}-{m}']=d/(m+'.npy')
    data=[]
    for j,(vis,views) in enumerate([(vis1,view1),(vis2,view2)]):
        both=summarize(pairs,np.load(views),tables)
        for m in TABLE_METHODS:
            score,=[r for r in rows(vis/m/'summary.csv') if r['section']=='all']
            cross,=[r for r in both if r['arm']==f'{j}-{m}' and r['group']=='all']
            strong,=[r for r in both if r['arm']==f'{j}-{m}' and r['group']=='strong']
            meta=json.loads((vis/m/'rendered.json').read_text())
            if int(score['valid'])!=192565612 or meta['missing']!=5:
                raise ValueError('lost query')
            data.append(dict(track=('fixed','revised')[j],arm=m,pairs=cross['pairs'],common=cross['common'],
                 median_m=cross['median_m'],p90_m=cross['p90_m'],strong_m=strong['median_m'],
                 local_gap_m=cross['local_gap_m'],geometry_points=meta['points'],
                 extra_rgb=meta.get('extra_points',0),total_points=meta['points']+meta.get('extra_points',0),
                 **{k:score[k] for k in ('views','valid','mae_cm','ok2_pct','ok5_pct','ok10_pct','miss_pct',
                    'close_pct','distant_pct','severe_hit_pct','edge10_pct','psnr','ssim','lpips')}))
    save(out,data)


def main(a):
    import imageio_ffmpeg
    cv2.setNumThreads(1)
    a.out.mkdir(parents=True,exist_ok=True)
    fonts=a.fonts
    if a.mode=='table':
        table(fonts,a.table).save(a.out/'comparison.png')
        return
    if a.mode=='report':
        paired_report((a.first/'matches',a.second/'matches'),a.first/'vis',a.second/'vis',
                      a.cams0,a.cams1,a.table)
        return
    cmd=[imageio_ffmpeg.get_ffmpeg_exe(),'-loglevel','error','-f','rawvideo','-s','1920x1080',
         '-pix_fmt','rgb24','-r','15','-i','-','-an','-c:v','libx264','-threads','5','-preset','fast',
         '-crf','17','-pix_fmt','yuv420p','-movflags','+faststart']
    if a.mode=='join':
        listing=a.out/'parts.txt'
        listing.write_text(''.join(f"file '{k}.mp4'\n" for k in ('A','B','table')))
        subprocess.run([cmd[0],'-v','error','-f','concat','-safe','0','-i',str(listing),
                        '-c','copy','-movflags','+faststart',str(a.out/'SplatGain_v3i.mp4')],check=True)
        return
    if a.mode=='end':
        img=table(fonts,a.table)
        img.save(a.out/'comparison.png')
        b=img.resize((1920,1080),Image.Resampling.LANCZOS).tobytes()
        with subprocess.Popen(cmd+[str(a.out/'table.mp4')],stdin=subprocess.PIPE) as proc:
            for _ in range(210):
                proc.stdin.write(b)
            proc.stdin.close()
            if proc.wait():
                raise RuntimeError('table encoding failed')
        return
    old=a.mode in ('A','preview')
    vis=(a.first if old else a.second)/'vis'
    times=np.load(a.times)
    stats={m:rows(vis/m/'scores.csv') for m in METHODS}
    title='A    冻结 v3g 轨迹    /    15 条长边' if old else 'B    再次修订轨迹    /    201 条长边'
    header=panel_base(fonts,names=COLS,title=title,
        subtitle='同轨同帧    /    v3i 按估计相机选择局部高斯并补色    ·    底行为参考深度与误差')
    plate=path_plate(fonts,(a.path0,a.path1),not old)
    def sample(k):
        return frame(a.ref,vis,k,METHODS)
    if a.mode=='preview':
        plate.save(a.out/'overview.png')
        for i in (191,549,931):
            compose(header,sample(FRAMES[i]),fonts,stats,i,times[FRAMES[i]],METHODS).save(a.out/f'view{i}.jpg',quality=92)
        return
    with subprocess.Popen(cmd+[str(a.out/f'{a.mode}.mp4')],stdin=subprocess.PIPE) as proc,ThreadPoolExecutor(3) as pool:
        still=plate.tobytes()
        for _ in range(120 if old else 90):
            proc.stdin.write(still)
        for start in range(0,len(FRAMES),9):
            for j,images in enumerate(pool.map(sample,FRAMES[start:start+9]),start):
                im=compose(header,images,fonts,stats,j,times[FRAMES[j]],METHODS)
                proc.stdin.write(im.tobytes())
            if not start%90:
                print('frame',start,flush=True)
        proc.stdin.close()
        if proc.wait():
            raise RuntimeError('film encoding failed')


if __name__=='__main__':
    p=ArgumentParser(description=__doc__)
    p.add_argument('mode',choices=['A','B','join','report','table','end','preview'])
    for k in ('fonts','ref','times','first','second','path0','path1','cams0','cams1','table','out'):
        p.add_argument(k,type=Path)
    main(p.parse_args())
