"""Re-render predictions from sealed fields. The corridor leaves the server only as counts."""
from pathlib import Path
from PIL import ImageDraw
import os,subprocess,sys
import cv2,numpy as np,torch
from experiments.v3l_film import MINT,WHITE,GOLD,TEXT,BG,STEEL,label,read,TITLES,SCENES,role,pairs,read_frames,foldqueries
from experiments.v3m_film import shade
from experiments.v3q_film import new,tile,frame_card,metric,W,H,RATE
from experiments.v3l_score import render,field,query_list
from experiments.v3s_forks import PUB,DATA

BASE=DATA.parent
VR=Path(os.environ['VR'])
COR=VR/'corridor'
TUM=[('ttt','v3r 原模型'),('relation','v3s 条件更新'),('go','GOFusion'),
     ('ddd','直接几何优化'),('pool','v3s 等参数 MLP')]
HELD=[('ttt','v3r 原模型'),('relation','v3s 条件更新'),('ddd','直接几何优化'),('pool','v3s 等参数 MLP'),
      ('go','GOFusion'),('limit_relation','限点 · 条件更新'),('limit_ddd','限点 · 直接优化'),('limit_pool','限点 · MLP')]

def footer(d,left,right,note):
    for k,t in enumerate([left,right]):label(d,(28+782*k,832),t,22,MINT if not k else GOLD,True)
    d.line((25,870,1573,870),fill='#34506C',width=1)
    label(d,(25,904),note,19,TEXT)
    label(d,(1570,904),'SplatGain    /    v3s',20,STEEL,True,'rm')

def card(*args):
    img=frame_card(*args)
    d=ImageDraw.Draw(img)
    d.rectangle((0,835,W,H),fill=BG)
    label(d,(67,875),'SplatGain    /    v3s         RGB-D    ·    3D Gaussian Splatting',22,STEEL)
    return img

def tum(j):
    scene=SCENES[j]
    p=DATA/'data'/('rgbd_dataset_freiburg'+scene)
    sensors={i:r for i,(_,_,r) in enumerate(pairs(p)[0]) if role(i,40)=='query'}
    sources={}; tables={}; models={}
    for a,_ in TUM:
        work=DATA if a in ('relation','pool') else VR/'run'
        key=f"{scene}/{a}_"+('0' if a in ('ddd','go') else '11')
        d=work/'scores'/key
        tables[a]={int(r['index']):r for r in read(d/'per_view.csv')}
        sources[a]=d
        if work==DATA:
            model,sha,_,_=field(work/'maps'/key,False)
            assert read(d/'summary.csv')[0]['map_sha']==sha
            models[a]=model
    assert all(set(t)==set(tables['ddd']) for t in tables.values())
    queries=dict(query_list(scene))
    assert list(queries)==list(sensors)
    for k,(i,r) in enumerate(sensors.items(),1):
        fr=next(read_frames([r],p))
        img,d=new(('开发回归' if j<4 else '训练来源回放')+'    /    '+TITLES[j],
            f'第 {i} 帧     ·     右上为深度误差在 10 cm 内的比例     ·     种子 11     ·     青色纠错，橙色误改',k,len(sensors))
        tile(img,d,0,np.rint(fr.rgb*255).astype('u1'),'TUM RGB-D','留出实拍')
        masks={}
        gt=fr.depth.astype('d')
        valid=(gt>=.3)&(gt<=8.)
        for t,(a,title) in enumerate(TUM,1):
            row=tables[a].get(i)
            if not row:
                assert queries[i].pose is None
                tile(img,d,t,None,title)
                continue
            if a in models:rgb,z=render(models[a],queries[i])
            else:
                with np.load(sources[a]/f'{i}.npz') as f:rgb,z=f['rgb'],f['z']
            ok=valid&(z>0)&(abs(z-gt)<=.1)
            assert int(ok.sum())==int(row['ok10']) and int(valid.sum())==int(row['valid'])
            tile(img,d,t,rgb,title,metric(row),a=='relation')
            masks[a]=ok
        gaps=[]
        for t,(a,title) in enumerate([('ddd','对直接优化'),('pool','对同参 MLP')],6):
            if not masks:
                tile(img,d,t,None,title)
                gaps.append('缺少参考位姿，跳过计分')
                continue
            fix=masks['relation']&~masks[a]
            harm=masks[a]&~masks['relation']
            rgb=np.full((480,640,3),[15,29,45],dtype='u1')
            rgb[valid]=[42,61,80]
            rgb[fix]=[55,238,196]
            rgb[harm]=[255,132,70]
            delta=int(fix.sum())-int(harm.sum())
            tile(img,d,t,rgb,'v3s '+title,f'{delta:+,} 像素',True,True)
            gaps.append(f'{title}     纠错 {fix.sum():,}     误改 {harm.sum():,}     净增 {delta:+,}')
        footer(d,*gaps,'TUM RGB-D   /   J. Sturm et al.   /   CC BY 3.0       漏面计错。播放速度与设备处理速度无关。')
        yield img

def corridor(n):
    order=foldqueries(n)
    groups=[]
    for a,title in HELD:
        d=(BASE/f'boards/{n}/{a}/scores' if a.removeprefix('limit_') in ('relation','pool')
           else COR/f'score/{n}/P1/{a}/X1')
        with np.load(d/'grid.npz') as z:
            assert np.array_equal(z['ids'],order)
            groups.append((title,read(d/'scores.csv'),z['cells'].astype('i8')))
    for j,i in enumerate(order):
        img,d=new(f'整圈留出    /    第 {n} 圈',f'第 {i} 帧     ·     修订轨迹与 X1 相机     ·     各区域 10 cm 正确率，青色高，红色低',j+1,len(order))
        count=groups[0][2][j,0]
        vals=[]
        for slot,(title,rows,cells) in enumerate(groups):
            row=rows[j]
            assert (cells[j,0]==count).all() and int(row['valid'])==count.sum()
            ok=cells[j,1]
            assert ok.sum()==int(row['ok10']) and int(row['index'])==i
            tile(img,d,slot,shade(count,ok),title,metric(row),slot in (1,5),True)
            vals.append(ok.sum())
        delta=lambda a,b:f'{100*(vals[a]-vals[b])/count.sum():+.5f} 个百分点'
        footer(d,'完整场    条件更新相对直接法     '+delta(1,2),'限点场    条件更新相对直接法     '+delta(5,6),
            '每格汇总 32 × 32 像素。限点场含颜色层不超过 125 万点，同点数不能代表同功耗。')
        yield img

def story():
    yield card('SPLATGAIN   /   v3s     01','改变直接几何方案值得吗？',
      '从同一起点比较六个等费用方案。以下画面固定种子 11，地图从空图连续重建。',
      [('位置替换','用未入选的表面组替换费用相同的已入选位置。'),
       ('动作替换','在相同位置和费用下改变对旧面与新增结构的修正。'),
       ('求解与复核','保留直接方案的选择权。成熟窗口暂写 64 个高斯，最终保留 48 个。'),
       ('数据范围','四段开发与三段训练来源分开。参考位姿缺失的查询保留空格。')]),6*RATE
    for j in range(7):
        for img in tum(j):yield img,3
    yield card('SPLATGAIN   /   v3s     02','用另外两圈的地图读出目标整圈',
      '三次留出均来自同一处走廊。建图和读出相机均固定，保留六个未定位时刻。',
      [('比较条件','在同一套真实传感器上，比较 v3r、条件更新、直接法、MLP 与 GOFusion。'),
       ('显示方式','上排为完整自研场，下排为外部基线及三种限点场。'),
       ('颜色','呈现区域正确率，深蓝表示有效参考不足。'),
       ('适用范围','估计相机条件下的地图对照，无独立轨迹真值。')]),7*RATE
    for n in (1,2,3):
        for img in corridor(n):yield img,1
    stats={int(v['h']):float(v['net_pp']) for v in read(PUB/'assignment_test.csv')
           if v['split']=='dev' and v['arm']=='relation'}
    yield card('SPLATGAIN   /   v3s     03','判断长期影响需要完整末图',
      '第四步与第八步使用同一历史的分支。上文影片以从空图开始的持续运行检验地图。',
      [('同历史第四步',f'四段开发序列，主组相对直接法 {stats[4]:+.5f} 个百分点。'),
       ('同历史第八步',f'同样条件下，主组相对直接法 {stats[8]:+.5f} 个百分点。'),
       ('完整运行','完整七段、三个训练种子和三圈留出结果见配套总表。'),
       ('数据署名','TUM RGB-D   /   J. Sturm et al.   /   IROS 2012   /   CC BY 3.0')]),6*RATE

@torch.inference_mode()
def encode():
    tmp=PUB/'preview.pending.mp4'
    with subprocess.Popen(['ffmpeg','-v','error','-nostdin','-y','-f','rawvideo','-pix_fmt','rgb24',
        '-s',f'{W}x{H}','-framerate',str(RATE),'-i','pipe:0','-an','-c:v','libx264','-threads','3',
        '-preset','medium','-crf','26','-pix_fmt','yuv420p','-movflags','+faststart',tmp],stdin=subprocess.PIPE) as enc:
        total=0
        for img,n in story():
            assert img.size==(W,H)
            enc.stdin.write(img.tobytes()*n)
            total+=n
            if total%160==0:print(total,flush=True)
        enc.stdin.close()
        assert enc.wait()==0
    assert total==2301 and tmp.stat().st_size<100*1024**2
    subprocess.run(['ffmpeg','-v','error','-xerror','-nostdin','-i',tmp,'-f','null','-'],check=True)
    tmp.replace(PUB/'comparison.mp4')
    print('checked',total,flush=True)
if __name__=='__main__':
    cv2.setNumThreads(1)
    torch.set_num_threads(1)
    if '--preview' in sys.argv:
        with torch.inference_mode():
            for j in range(7):next(tum(j)).save(BASE/f'tmp/head_{j}.png')
            next(corridor(1)).save(BASE/'tmp/board.png')
    else:encode()
