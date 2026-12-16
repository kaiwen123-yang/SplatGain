"""Present one unselected chronological pair and the complete four-round results."""
from argparse import ArgumentParser
from pathlib import Path
import subprocess

import cv2
import numpy as np
from PIL import Image,ImageDraw
from experiments.v3b_show import (AQUA,BLUE,CARD,CORAL,FPS,GOLD,H,INK,LIGHT,LINE,SUB,W,
                                   card,ffmpeg,fonts,put,verify)
from experiments.v3b_show_encode import narration
from experiments.v3b_show_film import Clip,ease,fill,picture,under
from experiments.v3c_score import QUERY
from experiments.v3c_table import RESULT,evidence,read,table


PAIR=(AQUA,GOLD)
METHOD=('SplatGain','GOFusion')
STORY=('两个版本的地图，沿同一条路线回看','同一批输入，同一条自估轨迹','放大细节，看书本、线缆和桌边',
       '深度相差多少？逐个看 14 个留出视角','只比较双方都有表面的像素，差距依然存在',
       '建好整张图与渲染一帧，谁更快？','同一张显卡上，建图时用了多少资源？','这段实拍的结论')
CANVAS=[18,652,1286]


def base(i):
    im=Image.new('RGB',(W,H),INK)
    p=ImageDraw.Draw(im)
    put(p,40,48,'SplatGain',37,AQUA,True,latin=True)
    put(p,248,48,' / ',33,SUB,True)
    put(p,298,48,'GOFusion',37,GOLD,True,latin=True)
    put(p,1873,48,f'TUM    /    fr1 · desk          D54     ·     RGB-D          {i+1:02d}  /  08',29,SUB,anchor='rm')
    p.line((36,91,1884,91),fill=LINE,width=2)
    put(p,37,148,STORY[i],47,LIGHT,True)
    return im,p


def headline(p,idx,caption):
    put(p,1874,149,f'{caption}    /    {idx:03d}',30,SUB,True,'rm')


def show_panels(im,p,panels):
    for k,(x,v) in enumerate(zip(CANVAS,panels,strict=True)):
        col=(LIGHT,*PAIR)[k]
        name=('相机实拍',*METHOD)[k]
        put(p,x+12,232,name,36,col,True,latin=k>0)
        if k:
            put(p,x+604,232,('C7 + D5   ·   32 步','完整积分   ·   全局精修')[k-1],24,SUB,anchor='rm')
        p.rectangle((x,273,x+615,736),fill=col)
        picture(im,v,x,274,616)


def line(p,y,record):
    for x,(text,c) in zip(CANVAS,record,strict=True):
        put(p,x+306,y,text,31,c,True,'mm',limit=597)


class Film:
    def __init__(self,folder):
        self.out=folder
        self.voice=(folder/'voice/lines.txt').read_text(encoding='utf-8-sig').splitlines()
        self.metric=evidence()
        self.movie=Clip(folder/'footage/comparison.mp4')
        self.runs=read(RESULT/'runs.csv')
        self.quality=read(RESULT/'views.csv')
        self.pairs=read(RESULT/'paired.csv')
        if self.movie.n!=573 or len(self.voice)!=16 or len(self.pairs)!=56:
            raise ValueError('missing frames, captions or comparisons')
        self.held={}
        for i in QUERY:
            with np.load(folder/'footage'/f'{i}.npz',allow_pickle=False) as z:
                panels=np.split(z['panels'],3,axis=1)
                masks=z['masks']
            scores=[]
            for j,mask in enumerate(masks):
                r,=[v for v in self.quality if v['trial']==str(j) and v['mode']=='bounded' and v['index']==str(i)]
                for value,k in [(1,'miss'),(2,'ok2'),(3,'near'),(4,'far')]:
                    if (mask==value).sum()!=int(r[k]):
                        raise ValueError((i,j,k))
                assert (mask!=0).sum()==int(r['valid'])
                scores.append(100*int(r['ok2'])/int(r['valid']))
            self.held[i]=(panels,masks,scores)
        if any(float(r['sg_m'])>=float(r['go_m']) for r in self.pairs):
            raise ValueError('the fixed common-hit message is no longer supported')
        self.lengths=[narration(self,k)[0] for k in range(8)]

    def pair(self,im,p,k,t):
        j=min(572,round(t*572))
        headline(p,j,'第一轮末图回看')
        show_panels(im,p,np.split(self.movie.get(j),3,axis=1))
        if k==0:
            line(p,809,[('原始 RGB',LIGHT),('自研系统',AQUA),('独立外部程序',GOLD)])
            put(p,960,901,'同一视角并排展示   ·   从第 0 对到第 572 对连续回放   ·   无画面增强',29,SUB,anchor='mm')
        else:
            line(p,808,[('原始配对   573',LIGHT),('建图输入   72 / 72',AQUA),('建图输入   72 / 72',GOLD)])
            put(p,960,900,'只用未参与建图的 14 个视角评分。画面按解说时长播放，原始分辨率均为 640 × 480。',28,SUB,anchor='mm')

    def detail(self,im,p,t):
        j=min(3,int(4*t))
        key,x,y,label=[(119,275,345,'蓝色书本'),(239,319,210,'桌面线缆'),
                       (399,350,328,'桌边和纸盒'),(479,340,285,'键盘和纸张')][j]
        panels,_,_=self.held[key]
        s=ease(min(1.,(t*4-j)*1.75))
        h=round(60-32*s)
        cx=max(h*4,min(x,640-h*4))
        cy=max(h*3,min(y,480-h*3))
        cropped=[a[cy-3*h:cy+3*h,cx-4*h:cx+4*h] for a in panels]
        headline(p,key,'留出视角')
        show_panels(im,p,cropped)
        line(p,812,[(f'约 {60/h:.1f} 倍   ·   {label}',LIGHT),('SSIM    0.4795',AQUA),('SSIM    0.4525',GOLD)])
        put(p,960,900,'采用相同裁剪。画面下方为全部留出视角的四轮均值。颜色 PSNR 只差 0.04 dB。',29,SUB,anchor='mm')

    def masks(self,im,p,t):
        i=QUERY[min(13,int(t*14))]
        panels,masks,stats=self.held[i]
        gray=cv2.cvtColor(panels[0],cv2.COLOR_RGB2GRAY)
        output=[panels[0]]
        for mask in masks:
            colors=np.repeat((gray[...,None]*.54+45).astype('uint8'),3,axis=-1)
            colors[mask==0]=[16,30,39]
            colors[mask==1]=[227,157,235]
            colors[mask==2]=[44,216,179]
            colors[mask==3]=[244,95,86]
            colors[mask==4]=[96,157,246]
            output.append(colors)
        headline(p,i,'留出视角')
        show_panels(im,p,output)
        line(p,805,[('本视角   ·   2 cm 正确率',LIGHT),*( (f'{v:.2f}%',LIGHT) for v in stats)])
        for x,c,s in [(56,AQUA,'误差 ≤ 2 cm'),(385,'#F45F56','过近 > 10 cm'),(725,'#609DF6','过远 > 10 cm'),
                      (1060,'#C5CDD2','其余命中'),(1360,'#E39DEB','漏面'),(1595,'#365263','实测无深度')]:
            p.rectangle((x,884,x+26,910),fill=c)
            put(p,x+41,897,s,26,SUB)

    def geometry(self,im,p,t):
        card(p,38,254,1154,580)
        put(p,80,315,'第一轮，逐视角的共同命中深度误差    /    cm',33,LIGHT,True)
        data=[v for v in self.pairs if v['pair']=='0']
        for h in range(0,41,10):
            y=742-h*9.1
            p.line((137,y,1155,y),fill=LINE,width=2)
            put(p,111,y,str(h),24,SUB,anchor='rm',latin=True)
        for j,r in enumerate(data):
            x=178+72*j
            for m,key in enumerate(['sg_m','go_m']):
                value=100*float(r[key])/int(r['common'])
                assert value<=40
                y=742-max(0.,9.1*value*ease(3.6*t-.075*j))
                p.rectangle((x-23+26*m,y,x-3+26*m,742),fill=PAIR[m])
            put(p,x,784,r['index'],23,SUB,anchor='mm',latin=True)
        card(p,1220,254,660,580)
        put(p,1266,313,'四轮平均   ·   误差越小越好',31,LIGHT,True)
        for j in range(2):
            y=417+j*182
            put(p,1266,y,METHOD[j],35,PAIR[j],True,latin=True)
            put(p,1266,y+80,f"{self.metric[j]['common_cm']:.2f} cm",63,PAIR[j],True,latin=True)
        put(p,1266,766,'全部 56 次配对读数方向一致',29,SUB)
        put(p,41,902,'含各自全部命中时为 7.33 和 17.65 cm。仅比较双方都命中的像素，差距为 10.26 cm。深度按统一限幅读取。',28,SUB)

    def speed(self,im,p,t):
        card(p,42,238,1155,591)
        put(p,88,311,'启动到落盘退出，每轮总耗时    /    秒',34,LIGHT,True)
        for j in range(4):
            put(p,85,415+110*j,f'第 {j+1} 轮',27,SUB)
            for m,method in enumerate(('sg','go')):
                r,=[r for r in self.runs if int(r['trial'])//2==j and r['method']==method]
                elapsed=float(r['elapsed_s'])
                y=382+110*j+42*m
                fill(p,236,y,700,22,elapsed/16*ease(3*t-j*.13),PAIR[m])
                put(p,1124,y+9,f'{elapsed:.2f} s',30,PAIR[m],True,'rm',True)
        card(p,1223,238,655,591)
        put(p,1265,309,'四轮中位数',34,LIGHT,True)
        for m in range(2):
            y=405+165*m
            put(p,1271,y,METHOD[m],30,PAIR[m],True,latin=True)
            put(p,1271,y+72,f"{self.metric[m]['elapsed_s']:.2f} s",56,PAIR[m],True,latin=True)
            put(p,1818,y+72,f"{self.metric[m]['fps']:.2f} 帧/秒",31,SUB,True,'rm')
        put(p,1269,757,'建图吞吐量约为 1.99 倍',33,LIGHT,True)
        put(p,39,895,'建成后渲染一帧的中位耗时    /    SplatGain  2.017 ms       GOFusion  1.967 ms       ·       两边都计入传回主机',29,SUB)

    def memory(self,im,p,t):
        for k,(label,unit,key,diff) in enumerate([
            ('峰值显存增量','MiB','gpu_mib','少 18.1%'),('峰值内存 RSS','MiB','rss_mib','少 30.3%'),
            ('末图高斯数量','个','points','多 55.7%')]):
            x=40+k*621
            card(p,x,249,595,570)
            put(p,x+37,318,label,35,LIGHT,True)
            for i,r in enumerate(self.metric):
                y=409+i*141
                put(p,x+36,y,METHOD[i],30,PAIR[i],True,latin=True)
                put(p,x+550,y,f'{r[key]:,.0f} {unit}',34,PAIR[i],True,'rm')
                fill(p,x+36,y+51,507,18,r[key]/max(e[key] for e in self.metric)*ease(3*t-.26*k),PAIR[i])
            put(p,x+36,733,diff,49,AQUA if k!=2 else LIGHT,True)
        put(p,41,895,'相同 8 核范围，独立进程轮流运行。显存每 10 ms 采样，扣除空闲基线。高斯数量与存储格式都会影响资源。',28,SUB)

    def last(self,im,p,t):
        put(p,44,260,'同一组输入，精度取四轮平均，资源与速度取四轮中位数。',30,SUB)
        for j,(label,k,unit,dp) in enumerate([('命中误差','hit_l1_cm','cm',2),('2 cm 正确率','ok2_pct','%',2),
                ('建图总时间','elapsed_s','s',2),('显存增量','gpu_mib','MiB',0)]):
            x=461+j*351
            put(p,x+165,372,label,30,LIGHT,True,'mm')
            for m,row in enumerate(self.metric):
                put(p,x+165,487+m*139,f'{row[k]:,.{dp}f} {unit}',41,PAIR[m],True,'mm')
        for m in (0,1):
            put(p,79,487+m*139,METHOD[m],46,PAIR[m],True,latin=True)
        for y in (420,553,698):
            p.line((44,y,1872,y),fill=LINE,width=2)
        put(p,47,777,'比较范围    ·    已封存的 C7 自估轨迹，未计跟踪时间。D5 对全段末图优化，未使用 Transformer。',30,LIGHT,True)
        put(p,47,855,'GOFusion 使用完整积分修正版。结论只覆盖这段真实序列的建图，尚未在 Jetson Orin NX 上验证。',29,SUB)

    def make(self,i,j,split):
        im,p=base(i)
        t=j/(self.lengths[i]-1)
        if i<2:
            at=(j+(self.lengths[0] if i else 0))/(sum(self.lengths[:2])-1)
            self.pair(im,p,i,at)
        else:
            (self.detail,self.masks,self.geometry,self.speed,self.memory,self.last)[i-2](im,p,t)
        under(im,p,self.voice[2*i+int(j/FPS>=split-.12)])
        p.rectangle((0,H-7,W,H),fill=LINE)
        p.rectangle((0,H-7,int((sum(self.lengths[:i])+j+1)/sum(self.lengths)*W),H),fill=AQUA)
        return im

    def encode(self):
        temp=self.out/'build'
        temp.mkdir(parents=True,exist_ok=True)
        speech=[]
        silent=temp/'silent.mp4'
        cmd=[ffmpeg(),'-v','error','-y','-f','rawvideo','-pix_fmt','rgb24','-s',f'{W}x{H}',
             '-r',str(FPS),'-i','-','-an','-c:v','libx264','-preset','veryfast','-crf','16',
             '-threads','4','-pix_fmt','yuv420p','-colorspace','bt709','-vf',
             'scale=out_color_matrix=bt709','-g','48',str(silent)]
        with subprocess.Popen(cmd,stdin=subprocess.PIPE) as proc:
            for i in range(8):
                count,split,audio=narration(self,i)
                print(i,round(sum(self.lengths[:i])/FPS,2),count,flush=True)
                speech.append(audio)
                for j in range(count):
                    proc.stdin.write(self.make(i,j,split).tobytes())
            proc.stdin.close()
            if proc.wait():
                raise RuntimeError('encoding failure')
        target=self.out/'SplatGain-vs-GOFusion.mp4'
        draft=temp/'combined.mp4'
        subprocess.run([ffmpeg(),'-v','error','-y','-i',str(silent),'-f','s16le','-ar','22050',
                        '-ac','1','-i','-','-map','0:v:0','-map','1:a:0','-c:v','copy','-c:a','aac',
                        '-b:a','128k','-movflags','+faststart',str(draft)],
                       input=np.concatenate(speech).tobytes(),check=True)
        receipt=verify(draft)
        assert (receipt['frames'],receipt['rate'],receipt['width'],receipt['height'])==(sum(self.lengths),FPS,W,H)
        decoded=subprocess.check_output([ffmpeg(),'-v','error','-i',str(draft),'-map','0:a:0',
                                         '-ar','22050','-ac','1','-f','s16le','-'])
        assert abs(len(decoded)/44100-receipt['seconds'])<.09
        print(receipt)
        draft.replace(target)
        table(self.metric).save(self.out/'SplatGain-vs-GOFusion.png')


if __name__=='__main__':
    parser=ArgumentParser(description=__doc__)
    parser.add_argument('--fonts',type=Path,required=True)
    parser.add_argument('--out',type=Path,required=True)
    a=parser.parse_args()
    cv2.setNumThreads(1)
    fonts(a.fonts)
    Film(a.out).encode()
