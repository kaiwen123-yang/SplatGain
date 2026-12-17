"""A local chapter per paired sequence. Holdouts and all camera samples use trial 0/1."""
from argparse import ArgumentParser
from pathlib import Path
import csv
import hashlib
import json
import subprocess
import wave

import cv2
import numpy as np
from PIL import Image,ImageDraw
from experiments.v3b_show import W,H,INK,AQUA,GOLD,LIGHT,LINE,SUB,fonts,put,verify,ffmpeg,card
from experiments.v3b_show_film import Clip
from experiments.v3c_across import collect
from experiments.v3c_board import NAMES,pairs_by_scene

FPS=24
CLIPS=('rgb','error')
SECONDS=(10,8)
COLOR=(AQUA,GOLD)


def manifest(path):
    with (path/'verified.csv').open() as f:
        rows=list(csv.DictReader(f))
    if [r['channel'] for r in rows]!=list(CLIPS):
        raise ValueError('missing clip')
    for r in rows:
        src=path/(r['channel']+'.mp4')
        if hashlib.sha256(src.read_bytes()).hexdigest()!=r['sha']:
            raise ValueError('changed local replay')
    return rows


def render_panel(pair,mode):
    a,b=pair['sg'],pair['go']
    name=NAMES[a['scene']]
    kind='补充轨迹' if a['category']=='recovery' else '重开帧诊断' if a['variant']!='equal' else '主对照'
    im=Image.new('RGB',(W,H),INK)
    p=ImageDraw.Draw(im)
    put(p,32,53,'SplatGain',36,AQUA,True,latin=True)
    put(p,251,53,'/',32,SUB)
    put(p,295,53,'GOFusion',36,GOLD,True,latin=True)
    put(p,1880,53,f'TUM   /   {name}    ·    {kind}',36,LIGHT,True,'rm',limit=1280)
    p.line((30,98,1890,98),fill=LINE,width=2)
    if mode=='rgb':
        text=f"同一条自估轨迹    ·    双方写入 {a['writes']} / {a['scheduled']} 帧    ·    末图按相同视角回看"
        lines=[('整段四轮中位数', '建图总时间   /   显存峰值增量', '单帧渲染 P50   /   高斯数'),
               *[(m,f"{r['elapsed_s']:.2f} 秒    /    {r['gpu_mib']:,.0f} MiB",
                    f"{r['rgb_ms']:.3f} 毫秒    /    {r['points']:,.0f} 个") for m,r in zip(('SplatGain','GOFusion'),(a,b))]]
    else:
        text=f"全部可评分的留出视角    ·    {a['scored']} / {a['queries']} 个    ·    按实测深度标色"
        lines=[('整段四轮平均', '命中误差   /   2 cm 正确率', '漏面率   /   PSNR'),
               *[(m,f"{r['hit_l1_cm']:.2f} 厘米    /    {r['ok2_pct']:.2f}%",
                   f"{r['miss_pct']:.2f}%    /    {r['psnr_db']:.2f} dB") for m,r in zip(('SplatGain','GOFusion'),(a,b))]]
    put(p,32,152,text,36,LIGHT,True,limit=1430)
    for j,(label,row,col) in enumerate(zip(('相机实拍','SplatGain','GOFusion'),lines,(LIGHT,*COLOR))):
        x=16+634*j
        put(p,x+9,234,label,36,col,True)
        if j:
            put(p,x+597,235,'C7 + D5   /   32 步' if j==1 else '深度与法向   /   全局精修',25,SUB,anchor='rm')
        card(p,x,765,618,143)
        put(p,x+309,808,row[1],32,col,True,'mm',limit=590)
        put(p,x+309,870,row[2],31,LIGHT,False,'mm',limit=590)
    if mode=='rgb':
        put(p,960,961,'第一轮两张末图取 240 个相同视角，按顺序等距展示。画面播放速度不代表建图速度。',30,SUB,False,'mm')
    else:
        for x,col,t in [(42,AQUA,'误差 ≤ 2 cm'),(355,'#ED6155','过近 > 10 cm'),(703,'#619CF6','过远 > 10 cm'),
                        (1042,SUB,'其余命中'),(1354,'#D38BF1','漏面'),(1594,'#456073','无实测深度')]:
            p.rectangle((x,950,x+24,974),fill=col)
            put(p,x+36,961,t,26,SUB)
    put(p,960,1031,'D54    ·    统一 640 × 480 输入和评价    ·    包含末尾优化，不计共同跟踪耗时    ·    仅工作站建图对照',25,SUB,False,'mm')
    return im


def render_frame(base,clip,ids,j,count):
    im=base.copy()
    p=ImageDraw.Draw(im)
    k=round(j*(len(ids)-1)/(count-1))
    img=clip.get(k)
    for a in range(3):
        part=img[:,a*640:(a+1)*640]
        im.paste(Image.fromarray(cv2.resize(part,(616,462),interpolation=cv2.INTER_AREA)),(16+634*a,277))
    put(p,1879,152,'观测编号   '+str(ids[k]).zfill(4),30,SUB,True,'rm')
    p.rectangle((0,H-6,W*(j+1)/count,H),fill=AQUA)
    return im


def chapter(out,pair,force=False):
    a=pair['sg']
    tag=a['scene']+'_'+a['variant']
    sources=out/tag
    data=manifest(sources)
    path=out/'parts'/(tag+'.mp4')
    if path.exists() and not force:
        if verify(path)['frames']==FPS*sum(SECONDS):
            return path
    tmp=path.with_suffix('.pending.mp4')
    cmd=[ffmpeg(),'-v','error','-y','-f','rawvideo','-pix_fmt','rgb24','-s',f'{W}x{H}',
         '-r',str(FPS),'-i','-','-an','-c:v','libx264','-preset','veryfast','-crf','17','-threads','3',
         '-pix_fmt','yuv420p','-colorspace','bt709','-vf','scale=out_color_matrix=bt709','-g','48',str(tmp)]
    with subprocess.Popen(cmd,stdin=subprocess.PIPE) as proc:
        for mi,(mode,seconds) in enumerate(zip(CLIPS,SECONDS)):
            base=render_panel(pair,mode)
            clip=Clip(sources/(mode+'.mp4'))
            ids=list(map(int,data[mi]['indices'].split()))
            if not (data[mi]['scene']==a['scene'] and clip.n==len(ids)==(240 if mi==0 else a['scored'])
                    and ids==sorted(set(ids)) and len(ids)<=seconds*FPS):
                raise ValueError('lost source image')
            for j in range(seconds*FPS):
                proc.stdin.write(render_frame(base,clip,ids,j,seconds*FPS).tobytes())
        proc.stdin.close()
        if proc.wait():
            raise RuntimeError('chapter encoding failed')
    if verify(tmp)['frames']!=FPS*sum(SECONDS):
        raise ValueError('chapter incomplete')
    tmp.replace(path)
    print('verified',path.name,flush=True)
    return path


def narration(out,paths):
    sign=out/'speech'
    target=out/'parts/speech.wav'
    rate=22050
    with wave.open(str(target),'wb') as dest:
        dest.setparams((1,2,rate,0,'NONE','not compressed'))
        for path in paths:
            scene=path.stem.rsplit('_',1)[0]
            for i,length in enumerate(SECONDS):
                with wave.open(str(sign/f'{scene}_{i}.wav'),'rb') as src:
                    if (src.getframerate(),src.getnchannels(),src.getsampwidth())!=(rate,1,2):
                        raise ValueError('voice format')
                    pcm=np.frombuffer(src.readframes(src.getnframes()),dtype='<i2')
                pad=length*rate-len(pcm)
                before=min(int(rate*.55),pad//2)
                if before<0 or np.max(np.abs(pcm.astype(float)))<100:
                    raise ValueError(('invalid voice clip',scene,i))
                dest.writeframes(np.pad(pcm,(before,pad-before)).astype('<i2').tobytes())
    return target


def finish(out,paths,voice=False):
    parts=out/'parts'
    (parts/'list.txt').write_text(''.join("file '"+p.name+"'\n" for p in paths),encoding='ascii')
    cmd=[ffmpeg(),'-v','error','-y','-f','concat','-safe','0','-i',str(parts/'list.txt')]
    if voice:
        audio=narration(out,paths)
        with wave.open(str(audio),'rb') as w:
            if abs(w.getnframes()/w.getframerate()-len(paths)*sum(SECONDS))>.04:
                raise ValueError('wrong narration length')
        cmd+=['-i',str(audio),'-c:a','aac','-b:a','128k']
    tmp=parts/'final.mp4'
    subprocess.run(cmd+['-c:v','copy','-movflags','+faststart',str(tmp)],check=True)
    meta=verify(tmp)
    if meta['frames']!=FPS*sum(SECONDS)*len(paths):
        raise ValueError('incomplete comparison')
    if voice:
        pcm=subprocess.check_output([ffmpeg(),'-v','error','-i',str(tmp),'-map','0:a:0',
                                     '-f','s16le','-ar','22050','-ac','1','-'])
        if abs(len(pcm)/44100-meta['seconds'])>.09:
            raise ValueError('narration out of sync')
    print(meta)
    tmp.replace(out/'SplatGain-GOFusion-TUM.mp4')


if __name__=='__main__':
    p=ArgumentParser(description=__doc__)
    p.add_argument('--out',type=Path,required=True)
    p.add_argument('--fonts',type=Path,required=True)
    p.add_argument('--only',nargs='+')
    p.add_argument('--force',action='store_true')
    p.add_argument('--finish',action='store_true')
    p.add_argument('--voice',action='store_true')
    a=p.parse_args()
    fonts(a.fonts)
    cv2.setNumThreads(1)
    (a.out/'parts').mkdir(parents=True,exist_ok=True)
    data=pairs_by_scene(collect())
    keys=sorted(data,key=lambda k:data[k]['sg']['category']!='standard')
    chapters=[chapter(a.out,data[k],a.force) for k in keys if not a.only or k in a.only]
    if a.finish:
        if len(chapters)!=len(keys):
            p.error('only join a complete comparison')
        finish(a.out,chapters,a.voice)
