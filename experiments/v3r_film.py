"""One auditable film. Public RGB-D views and coarse, non-photographic counts for the corridor."""
import os,sys,subprocess,cv2
from pathlib import Path
from PIL import Image,ImageDraw
import numpy as np
from experiments.v3l_film import (MINT,WHITE,GOLD,TEXT,BG,STEEL,label,read,TITLES,SCENES,
                                    role,pairs,read_frames,foldqueries)
from experiments.v3m_film import shade
from experiments.v3q_film import new,tile,frame_card,metric,W,H,RATE
from experiments.v3j_protocol import LAPS
from experiments.v3r_corridor import source

ROOT=Path(__file__).resolve().parents[1]/'results/v3r'
COR=Path(os.environ['COR'])
DATA=Path(os.environ['DATA'])
TUM=[('joint','v3q'),('ttt','v3r  Transformer'),('go','GOFusion'),('ddd','v3r  直接优化'),('mmm','v3r  同参 MLP')]
HELD=[('P0','joint','X0','原图 · 原定位'),('P0','joint','L0','原图 · 旧局部定位'),
      ('P0','joint','X1','原图 · 新定位'),('P1','joint','X1','重建 · v3q'),
      ('P1','ttt','X1','重建 · v3r'),('P1','ddd','X1','重建 · 直接优化'),
      ('P1','mmm','X1','重建 · MLP'),('P1','go','X1','重建 · GOFusion')]
ALL=[('P1',a,'inside',b) for a,b in [('joint','v3q'),('direct','直接优化 · 旧求解器'),('mlp','MLP · 旧求解器'),
    ('ttt','v3r  Transformer'),('ddd','直接优化 · 新求解器'),('mmm','MLP · 新求解器'),('go','GOFusion')]]


def footer(d,left,right,note):
    for k,s in enumerate((left,right)):
        label(d,(28+782*k,832),s,22,MINT if not k else GOLD,True)
    d.line((25,870,1573,870),fill='#34506C',width=1)
    label(d,(25,904),note,19,TEXT)
    label(d,(1570,904),'SplatGain    /    v3r',20,STEEL,True,'rm')


def tum(j):
    scene=SCENES[j]
    p=DATA/'data'/('rgbd_dataset_freiburg'+scene)
    folders={a:DATA/'scores'/scene/(a+('_0' if a in ('ddd','go') else '_11')) for a,_ in TUM}
    scores={a:{int(r['index']):r for r in read(d/'per_view.csv')} for a,d in folders.items()}
    assert all(set(q)==set(scores['ttt']) for q in scores.values())
    records=[(i,r) for i,(_,_,r) in enumerate(pairs(p)[0]) if role(i,40)=='query']
    for k,(i,r) in enumerate(records,1):
        fr=next(read_frames([r],p))
        gt=fr.depth.astype('d')
        valid=(gt>=.30)&(gt<=8.)
        group='开发回归' if j<4 else '训练来源回放'
        img,d=new(group+'    /    '+TITLES[j],f'第 {i} 帧      ·      右上为深度误差在 10 cm 内的比例      ·      种子 11      ·      青色纠错，橙色误改',k,len(records))
        tile(img,d,0,np.rint(fr.rgb*255.).astype('u1'),'TUM RGB-D','留出实拍')
        ok={}
        for index,(arm,title) in enumerate(TUM,1):
            row=scores[arm].get(i)
            if row is None:
                tile(img,d,index,None,title)
                continue
            with np.load(folders[arm]/f'{i}.npz') as z:
                tile(img,d,index,z['rgb'],title,metric(row),arm=='ttt')
                ok[arm]=valid&(z['z']>0)&(abs(z['z']-gt)<=.1)
            if int(ok[arm].sum())!=int(row['ok10']):raise ValueError('pixel mismatch')
        gaps=[]
        for t,(a,title) in enumerate([('joint','相对 v3q'),('ddd','相对直接优化')]):
            if not ok:
                tile(img,d,t+6,None,title)
                gaps.append('缺少参考位姿，跳过计分')
                continue
            gain=ok['ttt']&~ok[a]
            loss=~ok['ttt']&ok[a]
            rgb=np.full((480,640,3),[15,29,45],dtype='u1')
            rgb[valid]=[42,61,80]
            rgb[gain]=[55,238,196]
            rgb[loss]=[255,132,70]
            delta=int(gain.sum())-int(loss.sum())
            tile(img,d,t+6,rgb,'v3r '+title,f'{delta:+,} 像素',True,True)
            gaps.append(f'{title}      纠错 {gain.sum():,}      误改 {loss.sum():,}      净增 {delta:+,}')
        footer(d,*gaps,'TUM RGB-D    /    J. Sturm et al.    /    CC BY 3.0        逐帧比较，漏面计错。画面播放速度与处理速度无关。')
        yield img


def corridor(n):
    full=n=='all'
    order=sorted(sum([list(foldqueries(k)) for k in LAPS],[])) if full else foldqueries(n)
    keys=ALL if full else HELD
    groups=[]
    for b,a,m,label_ in keys:
        d=source(n,b,a,m)
        with np.load(d/'grid.npz') as q:
            assert np.array_equal(q['ids'],order)
            groups.append((label_,read(d/'scores.csv'),q['cells'].astype('i4')))
    C=np.load(COR/f'paths/{n}/queries.npy')
    for j,i in enumerate(order):
        title='三圈连续地图    /    同路段检查' if full else f'整圈留出    /    第 {n} 圈'
        info='同路段未写入的查询帧，不能当成整圈泛化' if full else '上排分离定位和重建，下排使用相同的新轨迹与新定位'
        if not np.isfinite(C[i]).all():info='定位缺失，按空白地图计分'
        img,d=new(title,f'第 {i} 帧      ·      {info}      ·      青色正确率高，红色低',j+1,len(order))
        vals=[]
        count=groups[0][2][j,0]
        for idx,(name,rows,cells) in enumerate(groups):
            r=rows[j]
            assert np.array_equal(cells[j,0],count)
            z=cells[j,1]
            assert z.sum()==int(r['ok10']) and int(r['index'])==i and count.sum()==int(r['valid'])
            tile(img,d,idx+int(full),shade(count,z),name,metric(r),idx==4-int(full),True)
            vals.append(z)
        def delta(a,b):
            return f"{100*(vals[a]-vals[b]).sum()/count.sum():+.4f} 个百分点"
        if full:
            tile(img,d,0,shade(count,vals[3]-vals[0],True),'v3r 减 v3q','±2 个百分点',True,True)
            footer(d,'v3r 相对 v3q     '+delta(3,0),'v3r 相对 GOFusion     '+delta(3,6),
               '三圈参与建图，所有方法共用修订轨迹。左上为差值，青色改善，橙色退化。其余格为 10 cm 正确率。')
        else:
            footer(d,'固定新定位，重建的变化     '+delta(3,2),'固定重建轨迹，v3r 相对 v3q     '+delta(4,3),
                '每格汇总 32 × 32 个像素，深蓝表示有效参考不足。所有基线在同一数据划分下测试。')
        yield img


def card(*args):
    im=frame_card(*args)
    d=ImageDraw.Draw(im)
    d.rectangle((0,835,W,H),fill=BG)
    label(d,(67,875),'SplatGain    /    v3r          RGB-D    ·    3D Gaussian Splatting',22,STEEL)
    return im


def story():
    yield card('SPLATGAIN    /    v3r      01','重投影以后，谁在决定地图质量？',
       '四段开发序列、三段训练来源回放，随后检验重访与三圈连续建图。',
       [('相同写入','每个成熟窗口先写 64 行，复核后保留 48 行。GOFusion 独立建图。'),
        ('可见性变化','重新计算主导像素的高斯，再联合调整相机、旧高斯和新增结构。'),
        ('交叉消融','位置与复核、同费用动作、连续解算三个环节分别替换，数值见总表。'),
        ('画面说明','TUM 固定种子 11。两幅变化图显示 v3r 纠错和误改的位置。')]),6*RATE
    for j in range(7):
        for frame in tum(j):yield frame,3
    yield card('SPLATGAIN    /    v3r      02','整圈留出，分别更换地图和相机',
       '每轮只用另外两圈建图。每格汇总 32 × 32 像素，六个未定位查询仍计分。',
       [('上排前三格','同一张 v3q 原图，分别用原定位、v3q 局部定位和修订后的新定位。'),
        ('上排第四格','用相同的 v3q 更新器从修订相机重建，再用同一套新定位读出。'),
        ('下排四格','用新轨迹和新定位比较 v3r、直接优化、同参 MLP 和 GOFusion。'),
        ('隐私与精度','只显示区域正确率，细微差别看下方数值。')]),7*RATE
    for n in LAPS:
        for frame in corridor(n):yield frame,1
    yield card('SPLATGAIN    /    v3r      03','一张地图覆盖三圈',
       '将三圈的独立里程计、跨圈匹配和表面观测一起优化，从头建图。',
       [('建图时刻','3,474 对彩色和深度观测，1,158 个锚，所有方法使用同一条修订轨迹。'),
        ('查询时刻','查询图像未写入地图，但相邻建图帧来自同一圈。'),
        ('左上角','v3r 相对同轨迹 v3q 的正确率差值，色阶限制在正负 2 个百分点。'),
        ('结论范围','这部分检查三圈覆盖，泛化判断请看前一章。')]),6*RATE
    for frame in corridor('all'):yield frame,1
    vals=read(ROOT/'primary.csv')
    def get(a):return next(float(r['ok10_pct']) for r in vals if r['split']=='dev' and r['arm']==a)
    yield card('SPLATGAIN    /    v3r      04','按同一预算检查学习型求解器',
       '以下为四段开发序列等权结果。学习组用三个种子的均值，直接法只计算一次。',
       [('10 cm 正确率',f"v3r   {get('ttt'):.5f}%         直接优化   {get('ddd'):.5f}%         MLP   {get('mmm'):.5f}%"),
        ('先看对照','轨迹改变、相机读出改变和求解器改变的贡献分开计算。'),
        ('适用边界','相同写入量不能证明相同耗时、能耗或板载性能。'),
        ('影像来源','TUM RGB-D   /   J. Sturm et al.   /   IROS 2012   /   CC BY 3.0')]),7*RATE


def encode():
    final=ROOT/'comparison.mp4'
    temp=final.with_suffix('.pending.mp4')
    with subprocess.Popen(['ffmpeg','-loglevel','error','-nostdin','-y','-f','rawvideo','-pix_fmt','rgb24',
              '-s',f'{W}x{H}','-framerate',str(RATE),'-i','pipe:0','-an','-c:v','libx264','-threads','3',
              '-preset','medium','-crf','26','-pix_fmt','yuv420p','-movflags','+faststart',temp],
              stdin=subprocess.PIPE) as encoder:
        n=0
        for frame,reps in story():
            assert frame.size==(W,H)
            encoder.stdin.write(frame.tobytes()*reps)
            n+=reps
            if n%240==0:print(n,flush=True)
        encoder.stdin.close()
        if encoder.wait():raise ValueError('ffmpeg')
    assert n==3543 and temp.stat().st_size<100*1024**2
    subprocess.run(['ffmpeg','-v','error','-xerror','-nostdin','-i',temp,'-f','null','-'],check=True)
    temp.replace(final)
    print(n,final.stat().st_size,flush=True)


if __name__=='__main__':
    cv2.setNumThreads(1)
    if '--preview' in sys.argv:
        for t,im in [('intro',next(story())[0]),('desk',next(tum(0)))]:
            im.resize((1080,637)).save(COR/('preview_'+t+'.jpg'),quality=92)
    else:encode()
