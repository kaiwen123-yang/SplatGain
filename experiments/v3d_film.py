"""Compare independent trajectories and held-view RGB-D in one local video."""
from argparse import ArgumentParser
from pathlib import Path
from functools import lru_cache
import hashlib
import wave
import subprocess

import numpy as np
import cv2
from PIL import Image,ImageDraw

from experiments.v3b_report import read
from experiments.v3b_show import W,H,INK,AQUA,GOLD,LIGHT,LINE,SUB,card,fonts,put,ffmpeg,verify
from experiments.v3b_show_film import Clip,screen,trail
from experiments.v3c_board import NAMES
from experiments.v3c_reel import manifest
from experiments.v3d_verify import BASE,check,ORDER

FPS=24
DUR=(10,8,8)
CAPS=('同一组传感器，各自估计相机并建图','相机轨迹   /   首次输出，逐时刻回看','不同地图，同一批留出视角的深度误差')
ARMS=('sg','stereo')
COL=(AQUA,GOLD)
LABEL=('SplatGain','GOFusion + 虚拟右图')


def start(s,index):
    im=Image.new('RGB',(W,H),INK)
    p=ImageDraw.Draw(im)
    put(p,39,52,'SplatGain',37,AQUA,True,latin=True)
    put(p,250,52,'/',35,SUB)
    put(p,292,52,'GOFusion',37,GOLD,True,latin=True)
    put(p,1879,52,'TUM RGB-D    /    '+NAMES[s]+f'       {ORDER.index(s)+1:02d}   /   07',
        32,LIGHT,True,'rm',limit=1150)
    p.line((37,99,1880,99),fill=LINE,width=2)
    put(p,36,153,CAPS[index],43,LIGHT,True)
    return im,p


def columns(s,data,index):
    im,p=start(s,index)
    first=data[0]
    if not index:
        text=f"跟踪输入 {first['attempts']} 个时刻   /   预定写图 {first['scheduled']} 次   /   画面为封存末图的同视角回看"
        text2='完整程序时间含输入适配、跟踪、建图、末尾优化和保存。播放速度不代表实际帧率。'
        lines=[('输出姿态数   /   程序耗时','显存峰值增量   /   内存峰值')]
        for r in data:
            lines.append((f"{r['poses']} 次    /    {float(r['elapsed_s']):.1f} 秒",
                          f"{float(r['gpu_mib']):,.0f} MiB    /    {float(r['rss_mib']):,.0f} MiB"))
    else:
        text=f"{first['scored']} / {first['queries']} 个留出视角有参考。每段按各自的首个共同有效姿态锚定地图。"
        text2=''
        lines=[('命中深度误差   /   2 cm 内正确率','漏面率   /   颜色 PSNR')]
        for r in data:
            lines.append((f"{float(r['hit_l1_cm']):.2f} 厘米    /    {float(r['ok2_pct']):.2f}%",
                          f"{float(r['miss_pct']):.2f}%    /    {float(r['psnr_db']):.2f} dB"))
    for j,(label,color,values) in enumerate(zip(('相机实拍',*LABEL),(LIGHT,*COL),lines)):
        x=16+634*j
        put(p,x+10,233,label,33,color,True)
        card(p,x,755,618,139)
        put(p,x+309,799,values[0],32,color,True,'mm',limit=600)
        put(p,x+309,859,values[1],29,LIGHT,True,'mm',limit=600)
    put(p,960,947,text,29,SUB,anchor='mm',limit=1830)
    if not index:
        put(p,960,1014,text2,28,SUB,anchor='mm',limit=1820)
    else:
        for x,c,tag in [(42,'#47DAB0','误差 ≤ 2 cm'),(368,'#F45F56','过近 > 10 cm'),(702,'#609DF6','过远 > 10 cm'),
                        (1032,SUB,'其余命中'),(1340,'#D18BD3','漏面'),(1593,'#415E70','无参考深度')]:
            p.rectangle((x,999,x+24,1023),fill=c)
            put(p,x+36,1013,tag,26,SUB)
    return im


def chart(s,data,points):
    im,p=start(s,1)
    card(p,38,224,917,670)
    for x,c,k in [(90,LIGHT,'动捕参考'),(315,AQUA,'SplatGain'),(574,GOLD,'GOFusion 适配版')]:
        p.rectangle((x,278,x+34,285),fill=c)
        put(p,x+45,281,k,27,c,True)
    xy=screen(np.concatenate([points[k][:,:2] for k in ['reference','sg_issued','stereo_issued']]),
              114,344,766,468).reshape(3,-1,2)
    for v in xy:
        trail(p,v,len(v)-1,'#294554',2,0)
    put(p,497,858,'俯视 XY 投影   ·   误差在三维空间计算',24,SUB,anchor='mm')
    for j,(r,color,name) in enumerate(zip(data,COL,LABEL)):
        y=224+346*j
        card(p,989,y,884,322)
        put(p,1034,y+52,name,35,color,True)
        put(p,1825,y+53,f"输出率    {float(r['coverage_pct']):.2f}%",27,SUB,anchor='rm')
        put(p,1033,y+136,'首次输出 ATE',30,SUB)
        put(p,1828,y+136,f"{float(r['issued_ate_cm']):.2f} cm",51,color,True,'rm',True)
        put(p,1033,y+219,'末态轨迹 ATE',30,SUB)
        put(p,1828,y+219,f"{float(r['final_ate_cm']):.2f} cm",40,LIGHT,True,'rm',True)
        put(p,1033,y+280,'首发相邻平移 RPE',26,SUB)
        put(p,1828,y+280,f"{float(r['issued_rpe_mm']):.2f} mm",30,LIGHT,True,'rm',True)
    put(p,960,948,f"采用双方和动捕都有位置的 {data[0]['common']} 个相同时刻。轨迹仅作旋转与平移对齐，保留尺度误差。",
        30,SUB,anchor='mm')
    put(p,960,1014,'两边都估计自己的位姿。虚拟右图只用当前彩色与深度图生成，没有输入参考轨迹。',27,SUB,anchor='mm')
    return im,xy


def render_chapter(out,s):
    folder=out/s
    rows=check(BASE/s,s)
    records=manifest(folder)
    with np.load(folder/'paths.npz',allow_pickle=False) as points:
        base,xy=chart(s,rows,points)
        keys=points['keys'].copy()
        for k,r in zip(ARMS,rows):
            for mode in ('issued','final'):
                rmse=np.sqrt(np.mean(np.square(points[k+'_'+mode]-points['reference']).sum(1)))*100
                if abs(rmse-float(r[mode+'_ate_cm']))>1.e-7:
                    raise ValueError('wrong trajectory')
    assert len(keys)==int(rows[0]['common'])
    dst=out/'parts'/(s+'.mp4')
    tmp=dst.with_suffix('.partial.mp4')
    cmd=[ffmpeg(),'-v','error','-y','-f','rawvideo','-pix_fmt','rgb24','-s',f'{W}x{H}',
         '-r',str(FPS),'-i','-','-an','-c:v','libx264','-preset','veryfast','-crf','17','-threads','3',
         '-pix_fmt','yuv420p','-colorspace','bt709','-vf','scale=out_color_matrix=bt709','-g','48',str(tmp)]
    with subprocess.Popen(cmd,stdin=subprocess.PIPE) as proc:
        for h,seconds in enumerate(DUR):
            if h!=1:
                record=records[h//2]
                clip=Clip(folder/(record['channel']+'.mp4'))
                ids=list(map(int,record['indices'].split()))
                if not (record['scene']==s and clip.n==len(ids)==(240 if h==0 else int(rows[0]['scored']))):
                    raise ValueError('different input')
                panel=columns(s,rows,h)
            for j in range(seconds*FPS):
                t=j/(seconds*FPS-1)
                if h==1:
                    im=base.copy()
                    p=ImageDraw.Draw(im)
                    k=round(t*(len(keys)-1))
                    for v,c in zip(xy,[LIGHT,AQUA,GOLD]):
                        trail(p,v,k,c,4,8)
                    i=keys[k]
                else:
                    k=round(t*(len(ids)-1))
                    i=ids[k]
                    im=panel.copy()
                    pic=clip.get(k)
                    for l in range(3):
                        part=pic[:,l*640:(l+1)*640]
                        im.paste(Image.fromarray(cv2.resize(part,(616,462),interpolation=cv2.INTER_AREA)),(16+634*l,268))
                    p=ImageDraw.Draw(im)
                put(p,1876,155,f'观测编号   {i:04d}',29,SUB,True,'rm')
                p.rectangle((0,H-6,t*W,H),fill=AQUA)
                proc.stdin.write(im.tobytes())
        proc.stdin.close()
        if proc.wait():
            raise RuntimeError('encoding error')
    if verify(tmp)['frames']!=FPS*sum(DUR):
        raise ValueError('truncated chapter')
    tmp.replace(dst)
    print('checked',s,flush=True)


def assemble(out):
    parts=out/'parts'
    entries=[]
    audio=parts/'narration.wav'
    with wave.open(str(audio),'wb') as stream:
        rate=22050
        stream.setparams((1,2,rate,0,'NONE','not compressed'))
        for s in ORDER:
            p=parts/(s+'.mp4')
            if not p.exists():
                raise FileNotFoundError(p)
            entries.append("file '"+p.name+"'")
            for i,seconds in enumerate(DUR):
                with wave.open(str(out/'speech'/f'{s}_{i}.wav'),'rb') as wav:
                    assert (wav.getnchannels(),wav.getsampwidth(),wav.getframerate())==(1,2,rate)
                    data=np.frombuffer(wav.readframes(wav.getnframes()),'<i2')
                blank=rate*seconds-len(data)
                if blank<0:
                    raise ValueError('long narration '+s)
                lead=min(int(rate*.55),blank//2)
                stream.writeframes(np.pad(data,(lead,blank-lead)).astype('<i2').tobytes())
    (parts/'index.txt').write_text('\n'.join(entries)+'\n')
    tmp=parts/'complete.mp4'
    subprocess.run([ffmpeg(),'-v','error','-y','-f','concat','-safe','0','-i',str(parts/'index.txt'),'-i',str(audio),
                    '-c:v','copy','-c:a','aac','-b:a','128k','-movflags','+faststart',str(tmp)],check=True)
    info=verify(tmp)
    pcm=subprocess.check_output([ffmpeg(),'-v','error','-i',str(tmp),'-map','0:a:0','-f','s16le','-ar','22050','-ac','1','-'])
    if info['frames']!=FPS*sum(DUR)*len(ORDER) or abs(len(pcm)/44100-info['seconds'])>.09:
        raise ValueError('incomplete stream')
    print(info)
    tmp.replace(out/'SplatGain-GOFusion-independent.mp4')


if __name__=='__main__':
    parser=ArgumentParser(description=__doc__)
    parser.add_argument('--out',type=Path,required=True)
    parser.add_argument('--fonts',type=Path,required=True)
    parser.add_argument('--scenes',nargs='+',choices=ORDER)
    parser.add_argument('--finish',action='store_true')
    a=parser.parse_args()
    fonts(a.fonts)
    cv2.setNumThreads(1)
    (a.out/'parts').mkdir(exist_ok=True,parents=True)
    for s in a.scenes or []:
        render_chapter(a.out,s)
    if a.finish:
        assemble(a.out)
