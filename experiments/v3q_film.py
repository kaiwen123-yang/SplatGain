"""One comparison film. Public TUM frames only, aggregate grid counts on the private route."""
import os,sys,subprocess
from pathlib import Path
from PIL import Image,ImageDraw
import numpy as np
import cv2
from experiments.v3l_film import (MINT,WHITE,GOLD,TEXT,BG,STEEL,label,chapter,read,TITLES,SCENES,
                                    role,pairs,read_frames,unpack,decode,foldqueries)
from experiments.v3m_film import shade

ROOT=Path(__file__).resolve().parents[1]/'results/v3q'
COR=Path(os.environ['COR'])
DATA=Path(os.environ['DATA'])
W,H=1600,944
RATE=12
ARMS=[('coupled','v3p  主组'),('joint','v3q  条件更新'),('adaptive','v3p  可变配额'),
      ('go','GOFusion'),('direct','直接联合优化'),('mlp','等参数 MLP'),('skip','v3q  允许少写')]


def new(title,note,idx,total):
    img=Image.new('RGB',(W,H),BG)
    d=ImageDraw.Draw(img)
    label(d,(27,44),title,34,WHITE,True)
    label(d,(30,85),note,20,TEXT)
    label(d,(1569,47),f'{idx:03d}  /  {total:03d}',23,MINT,True,'rm')
    d.rectangle((1264,80,1570,86),fill='#28465A')
    d.rectangle((1264,80,1264+int(306*idx/total),86),fill=MINT)
    return img,d


def tile(img,d,j,rgb,name,val='',highlight=False,nearest=False):
    x=24+(j%4)*391
    y=113+(j//4)*341
    d.rectangle((x,y,x+379,y+327),fill='#172C43')
    label(d,(x+10,y+21),name,21,MINT if highlight else WHITE,True)
    label(d,(x+368,y+21),val,20,GOLD,True,'rm')
    if rgb is None:
        label(d,(x+190,y+183),'缺参考位姿',23,STEEL,False,'mm')
    else:
        thumb=cv2.resize(rgb,(380,285),interpolation=cv2.INTER_NEAREST if nearest else cv2.INTER_AREA)
        img.paste(Image.fromarray(thumb),(x,y+43))


def counts(d,data,note):
    for j,key in enumerate(('joint','skip')):
        x=25+786*j
        label(d,(x,832),'条件组' if j==0 else '少写组',21,MINT,True)
        if key in data:
            a,b=data[key]
            label(d,(x+125,832),f'纠错  {a:,}',21,MINT,True)
            label(d,(x+340,832),f'误改  {b:,}',21,GOLD,True)
            label(d,(x+555,832),f'净增  {a-b:+,}',21,WHITE,True)
        else:label(d,(x+125,832),'该查询无有效评分',19,TEXT)
    d.line((25,870,1573,870),fill='#34506C',width=1)
    label(d,(25,904),note,19,TEXT)
    label(d,(1570,904),'SplatGain    /    v3q',20,STEEL,True,'rm')


def metric(r):return f"{100*int(r['ok10'])/int(r['valid']):.2f}%"


def tum(j):
    scene=SCENES[j]
    p=DATA/'data'/('rgbd_dataset_freiburg'+scene)
    paths={a:DATA/'scores'/scene/(a+('_0' if a in ('direct','go') else '_11')) for a,_ in ARMS}
    tables={a:{int(r['index']):r for r in read(d/'per_view.csv')} for a,d in paths.items()}
    if any(set(r)!=set(tables['joint']) for r in tables.values()):raise ValueError('different images')
    records=[(i,r) for i,(_,_,r) in enumerate(pairs(p)[0]) if role(i,40)=='query']
    for k,(i,r) in enumerate(records,1):
        fr=next(read_frames([r],p))
        gt=fr.depth.astype('d')
        valid=(gt>=.30)&(gt<=8.)
        group='开发检验' if j<4 else '训练内回放'
        img,d=new(group+'    /    '+TITLES[j],f'第 {i} 帧      ·      右上为 10 cm 内正确率      ·      下方像素变化相对v3p 主组      ·      固定种子 11',k,len(records))
        tile(img,d,0,np.rint(fr.rgb*255.).astype('u1'),'TUM RGB-D','留出实拍')
        good={}
        for index,(arm,title) in enumerate(ARMS,1):
            row=tables[arm].get(i)
            if row is None:
                tile(img,d,index,None,title)
                continue
            with np.load(paths[arm]/f'{i}.npz') as z:
                tile(img,d,index,z['rgb'],title,metric(row),arm in ('joint','skip'))
                good[arm]=valid&(z['z']>0)&(abs(z['z']-gt)<=.1)
                if int(good[arm].sum())!=int(row['ok10']):raise ValueError('pixel mismatch')
        gap={key:(int((good[key]&~good['coupled']).sum()),int((~good[key]&good['coupled']).sum()))
             for key in ('joint','skip')} if good else {}
        counts(d,gap,'TUM RGB-D   /   Sturm et al.   /   CC BY 3.0      ·      共同初始轨迹，相同步调的主对照，少写组只限制预算上限。')
        yield img


def corridor(n):
    order=foldqueries(n)
    base=COR/f'maps/{n}/vis'
    rows={a:read(base/a/'scores.csv') for a,_ in ARMS}
    heat={}
    for key,_ in ARMS:
        if key in ('go','coupled','adaptive') and not (base/key/'grid.npz').exists():continue
        with np.load(base/key/'grid.npz') as q:
            assert np.array_equal(q['ids'],order)
            heat[key]=q['cells'].astype('i4')
    for j,i in enumerate(order):
        ref=unpack(COR/f'indoor_check_1219/reference/{i}.depth',(480,640),'<u2')
        valid=(ref>=300)&(ref<=8000)
        def grid(x):return x.reshape(15,32,20,32).sum((1,3)).astype('i4')
        total=grid(valid)
        img,d=new(f'整圈留出    /    第 {n} 圈',f'第 {i} 帧      ·      每格 32 × 32 像素      ·      青色正确率高，红色低，深蓝为参考不足',j+1,len(order))
        ok={}
        for idx,(a,name) in enumerate(ARMS,1):
            r=rows[a][j]
            if a in heat:
                assert np.array_equal(heat[a][j,0],total)
                part=heat[a][j,1]
            else:
                depth=decode(base/a,i)[1]
                part=grid(valid&(depth>0)&(np.abs(depth-ref*.001)<=.1))
            if part.sum()!=int(r['ok10']) or int(r['index'])!=i:raise ValueError('sequence mismatch')
            ok[a]=part
            tile(img,d,idx,shade(total,part),name,metric(r),a in ('joint','skip'),True)
        tile(img,d,0,shade(total,ok['joint']-ok['coupled'],True),'条件组减 v3p','±2 个百分点',False,True)
        delta={a:(int(rows[a][j]['recovered']),int(rows[a][j]['damaged'])) for a in ('joint','skip')}
        assert all(g-b==(ok[a]-ok['coupled']).sum() for a,(g,b) in delta.items())
        counts(d,delta,'左上为正确率差值，青色改善，橙色退化。两组的纠错与误改均相对v3p 主组。公开画面仅含区域统计。')
        yield img


def frame_card(title,headline,body,items):
    im=Image.new('RGB',(W,H),BG)
    d=ImageDraw.Draw(im)
    d.rectangle((64,74,74,157),fill=MINT)
    label(d,(104,116),title,30,MINT,True)
    label(d,(64,231),headline,58,WHITE,True)
    label(d,(66,331),body,29,TEXT)
    for j,(a,b) in enumerate(items):
        y=456+j*95
        d.line((65,y-47,1535,y-47),fill='#314660')
        label(d,(67,y),a,28,GOLD,True)
        label(d,(345,y),b,26,WHITE)
    label(d,(67,875),'SplatGain    /    v3q          RGB-D    ·    3D Gaussian Splatting',22,STEEL)
    return im


def cards():
    yield frame_card('SPLATGAIN    /    v3q     01','同一块表面，什么值得修正？',
       '前三列比较已有方案、条件更新和可变配额。右上为单帧 10 cm 深度正确率。',
       [('条件更新','把相机修正、已有表面、子点出生及两种修正的交互分开估计。'),
        ('重投影','在候选区域以外重新渲染，检查整步、半步、四分之一步和原相机。'),
        ('严格配额','同条件直接法、MLP 和 Transformer 每个成熟窗口先写 64 个 UID，保留 48 个。'),
        ('允许少写','只设置上限，可以不执行，也可以在复核时全部撤销。')])
    yield frame_card('SPLATGAIN    /    v3q     02','走廊三圈逐圈留出',
       '按 32 × 32 像素汇总。所有方法使用同一组主评测相机，保留定位失败。',
       [('地图来源','每次保留另外两圈。区域图只显示正确率，未展示私人实拍或绝对深度。'),
        ('颜色','青色正确率高，红色低，深蓝表示该格有效参考不足。'),
        ('左上角','条件组相对 v3p 主组的变化，青色改善，橙色退化。色阶限制在正负 2 个百分点。'),
        ('定位对照','另外两套定位在相同封存地图上重读，见总表。未混入主组成绩。')])
    yield frame_card('SPLATGAIN    /    v3q     03','三种子平均和失效位置见总表',
       '影片中学习方法固定种子 11。播放速度不代表处理速度。',
       [('几何变化','同一有效参考像素由错变对算纠错，由对变错算误改。漏面计错。'),
        ('评测单位','四段开发检验与三段训练内回放分开报告。三折走廊来自同一路线。'),
        ('比较条件','相同写入量不表示相同计算开销。GOFusion 和两个 v3p 版本重读原封存地图。'),
        ('公开图像','TUM RGB-D   /   J. Sturm et al.   /   IROS 2012   /   CC BY 3.0')])


def story():
    intro,mid,end=cards()
    yield intro,6*RATE
    for j in range(7):
        for frame in tum(j):yield frame,3
    yield mid,6*RATE
    for n in [1,2,3]:
        for frame in corridor(n):yield frame,1
    yield end,7*RATE


def encode():
    final=ROOT/'comparison.mp4'
    temp=final.with_suffix('.pending.mp4')
    with subprocess.Popen(['ffmpeg','-loglevel','error','-nostdin','-y','-f','rawvideo','-pix_fmt','rgb24',
              '-s',f'{W}x{H}','-framerate',str(RATE),'-i','pipe:0','-an','-c:v','libx264','-threads','3',
              '-preset','medium','-crf','26','-pix_fmt','yuv420p','-movflags','+faststart',temp],
              stdin=subprocess.PIPE) as encoder:
        n=0
        for frame,reps in story():
            if frame.size!=(W,H):
                padded=Image.new('RGB',(W,H),BG)
                padded.paste(frame.resize((1416,944)),(92,0))
                frame=padded
            encoder.stdin.write(frame.tobytes()*reps)
            n+=reps
        encoder.stdin.close()
        if encoder.wait():raise ValueError('ffmpeg')
    if n!=2301:raise ValueError('missing frames')
    subprocess.run(['ffmpeg','-v','error','-xerror','-nostdin','-i',temp,'-f','null','-'],check=True)
    temp.replace(final)
    print(n,final.stat().st_size,flush=True)


if __name__=='__main__':
    cv2.setNumThreads(1)
    if '--tum' in sys.argv:
        next(tum(0)).resize((1040,614)).save(COR/'early.jpg',quality=91)
    elif '--preview' in sys.argv:
        for t,im in [('office',next(tum(0))),('lap',next(corridor(1)))]:
            im.resize((1040,614)).save(COR/(t+'.jpg'),quality=91)
    else:encode()
