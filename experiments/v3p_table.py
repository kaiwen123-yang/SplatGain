"""Single Chinese evidence sheet, generated solely from verified result files."""
from pathlib import Path
from statistics import mean
import os
from PIL import Image,ImageDraw
from experiments.v3l_film import label,TITLES,SCENES,read

OUT=Path('results/v3p')
COR=Path(os.environ['COR'])
INK='#112941'
GRAY='#496175'
TEAL='#00736A'
BLUE='#174969'
BG='#FFFFFF'
LIGHT='#F3F7FA'
BAND='#DFEAF1'
MINT='#DAF3EA'
RUST='#994226'
NAMES={'coupled':'v3p   联合求解','direct':'直接联合优化','mlp':'同参数 MLP','surface':'v3o   固定相机',
       'synchronized':'v3o   同步复核','go':'GOFusion','plain':'普通融合','motion':'只回放相机',
       'freeze':'冻结相机','old':'仅编辑旧高斯','static':'固定求解权重','blind':'关闭网络复核',
       'local':'无跨组注意力','short':'仅第 4 步监督','noexchange':'无等费换组监督',
       'directold':'仅旧高斯 直接法','mlpold':'仅旧高斯 MLP','directfix':'冻结相机 直接法',
       'mlpfix':'冻结相机 MLP','shared':'共享位姿 联合组','sharedmlp':'共享位姿 MLP',
       'revisit':'补充训练 联合组','revisitmlp':'补充训练 MLP','adaptive':'可变配额＋相机检查',
       'flexmlp':'可变配额＋检查 MLP','flexdirect':'可变配额＋检查 直接法',
       'freebirth':'仅放开新增配额','guard':'仅增加相机检查'}


def table():
    macro=read(OUT/'macro.csv')
    corridor=read(OUT/'corridor.csv')
    scenes=read(OUT/'by_scene.csv')
    comp=read(OUT/'influence.csv')
    index={(r['split'],r['arm']):r for r in macro}
    full={(int(r['fold']),r['arm']):r for r in corridor}
    lookup={(r['scene'],r['arm']):r for r in scenes}
    im=Image.new('RGB',(2470,6700),BG)
    d=ImageDraw.Draw(im)
    def word(x,y,s,n=29,color=INK,b=False,anchor='lm'):label(d,(x,y),s,n,color,b,anchor)
    def rect(x,y,r,b,col):d.rectangle((x,y,r,b),fill=col)
    def row(cols,y,numbers,size=28,ink=INK,b=False):
        for x,s in zip(cols,numbers,strict=True):word(x,y,s,size,ink,b,'rm')
    def group(title,extra):
        nonlocal y
        rect(50,y,2420,y+55,BAND)
        word(71,y+27,title,29,BLUE,True)
        word(2394,y+27,extra,26,GRAY,False,'rm')
        y+=56
    def prefix(txt,tag,j):
        col=TEAL if tag=='coupled' else INK
        if tag=='coupled' or j%2==0:rect(50,y,2420,y+48,MINT if tag=='coupled' else LIGHT)
        word(72,y+24,txt,28,col,tag=='coupled')
        return col
    rect(0,0,2470,198,INK)
    rect(62,42,72,151,'#6AE8CA')
    word(104,70,'SplatGain v3p    /    相机、旧高斯与新结构联合求解',52,BG,True)
    word(105,143,'七段 TUM RGB-D     ·     三折实采走廊     ·     每个成熟窗口写 64 个 UID，撤回 16 个，保留 48 个',31,'#C4DFEA')
    word(2397,67,'IROS     /     2026.12.21',30,'#74E4D0',True,'rm')
    y=221
    cols=[670,880,1073,1295,1513,1681,1891,2054,2225,2402]
    word(70,y+19,'方法与对照条件',30,INK,True)
    row(cols,y+19,['点数 / 万','MAE ↓','截断 ↓','10 cm 内 ↑','边缘 10 cm ↑','漏面 ↓','PSNR ↑','SSIM ↑','LPIPS ↓','误改 ↓'],26,INK,True)
    y+=50
    def metrics(order,source='dev',limit=False):
        nonlocal y
        for j,a in enumerate(order):
            in_tum=source!='lap'
            name=('limit_' if limit else '')+a
            r=index[source,name] if in_tum else full[0,name]
            color=prefix(NAMES[a],a,j)
            pts=float(r['points']) if in_tum else float(r['geometry'])+float(r['colour'])
            vals=[f'{pts/1e4:.2f}']
            for k,n in [('mae_cm',4),('capped_cm',4),('ok10_pct',5),('edge10_pct',3),('miss_pct',3),
                        ('psnr',4),('ssim',4),('lpips',4)]:
                vals.append(format(float(r[k]),f'.{n}f'))
            vals.append(f"{float(r['harm_pp']):.4f}" if in_tum else '—')
            row(cols,y+24,vals,28,color,a=='coupled')
            y+=49
        y+=12
    main=['coupled','direct','mlp','surface','synchronized','go']
    group('A     开发检验   /   fr1 四段','81 个查询    ·    各场景等权    ·    学习组取 11、29、47 三种子平均')
    metrics(main+['plain','motion','freeze','old'])
    group('B     训练内回放   /   fr2 与 fr3 三段','224 个查询中 206 个可评分    ·    缺参考不参与像素比较')
    metrics(main+['plain','freeze','old'],'training')
    group('C     完整场   /   三折走廊','1,158 个查询    ·    含 6 次定位缺失    ·    同一路线，固定种子 11')
    metrics(main+['freeze','old','shared','sharedmlp'],'lap')
    group('D     走廊限点   /   几何与颜色总计不超过 125 万点','同一批原有高斯准入位置，新增子高斯计入上限')
    metrics(['coupled','direct','mlp','freeze'],'lap',True)
    group('E     机制消融   /   fr1 四段','只编辑旧点时，初写及保留额度均由已有高斯使用')
    metrics(['freeze','directfix','mlpfix','old','directold','mlpold','shared','sharedmlp','blind','static','local','short','noexchange'])
    further=['revisit','revisitmlp','freebirth','guard','adaptive','flexdirect','flexmlp']
    group('F     追加对照   /   fr1 四段','两组补充训练共用状态池    ·    可变配额按相同总费用竞争    ·    不替换预设主组')
    metrics(further)
    group('G     追加对照   /   三折走廊','相机检查只使用当前见证中的其他区域    ·    全局查询相机保持不变')
    metrics(further,'lap')
    word(64,y+18,'单位     MAE 与截断误差用 cm，PSNR 用 dB，正确率、漏面和误改用 %。TUM 误改相对普通融合，走廊纠错与误改见逐折台账。',26,GRAY)
    word(64,y+57,'MAE 仅计命中，截断误差将漏面计入 100 cm。浅绿为预设主组。点数、显存与总算力没有完全对齐。额外小数位供复核，不能表示显著性。',26,GRAY)
    y+=113
    group('H     10 cm 正确率的配对差   /   fr1 四段','左侧方法减右侧方法    ·    单位为百分点    ·    删场景或删帧时重算分母')
    cols2=[1085,1295,1520,1948,2397]
    word(72,y+26,'比较双方',27,INK,True)
    row(cols2,y+26,['平均差','胜出场景','胜出种子','逐一删场景的范围','逐一删帧的范围'],26,INK,True)
    y+=53
    for j,(a,b) in enumerate([('coupled','direct'),('coupled','mlp'),('coupled','surface'),('coupled','freeze'),
                ('coupled','old'),('coupled','blind'),('revisit','revisitmlp'),('adaptive','flexdirect'),('adaptive','flexmlp')]):
        r,=[z for z in comp if z['split']=='dev' and z['arm']==a and z['control']==b]
        if not j%2:rect(50,y,2420,y+47,LIGHT)
        word(72,y+24,NAMES[a]+'    /    '+NAMES[b],27,INK)
        def interval(k):return f"{float(r[k+'_min']):+.5f}   至   {float(r[k+'_max']):+.5f}"
        plus=float(r['improvement'])
        row(cols2,y+24,[f'{plus:+.5f}',r['scene_wins']+' / 4',r['seeds_won']+' / 3',
             interval('loo_scene'),interval('loo_frame')],27,TEAL if plus>0 else RUST)
        y+=48
    y+=28
    if (OUT/'factorial.csv').exists():
        factorial=read(OUT/'factorial.csv')
        assert len(factorial)==58
        group('I     相机修正和新增结构的交互   /   相同总写入量','前四列为 10 cm 正确率 %    ·    交互为两者均开减两项单开再加两者均关，单位为百分点')
        cols4=[1015,1360,1710,2050,2395]
        word(72,y+26,'范围及编辑器',27,INK,True)
        row(cols4,y+26,['两者均关','仅开相机修正','仅开新增结构','两者均开','交互差'],26,INK,True)
        y+=53
        for split,prefixes in [('fr1',('1_',)),('训练内',('2_','3_')),('走廊',('lap',))]:
            for j,(tag,caption) in enumerate([('fixedold','Transformer'),('directfixedold','直接法'),('mlpfixedold','MLP')]):
                q=[v for v in factorial if v['scene'].startswith(prefixes) and v['arm']==tag]
                w=[float(v['valid']) if split=='走廊' else 1. for v in q]
                if j!=1:rect(50,y,2420,y+47,LIGHT)
                word(72,y+24,split+'    /    '+caption,27,INK)
                cells=[sum(float(v[t])*wt for v,wt in zip(q,w,strict=True))/sum(w)
                       for t in ('neither','pose_only','child_only','both','interaction_pp')]
                row(cols4,y+24,[f'{v:.5f}' for v in cells[:-1]]+[f'{cells[-1]:+.5f}'],27)
                y+=48
            y+=8
        y+=16
    rect(50,y,2420,y+64,INK)
    word(70,y+32,'真实序列或留出圈',27,BG,True)
    word(1155,y+32,'10 cm 内正确率   /   %   ↑',27,BG,True,'mm')
    word(2097,y+32,'PSNR   /   dB   ↑',27,BG,True,'mm')
    y+=66
    cols3=[690,897,1107,1310,1512,1716,1955,2170,2396]
    word(70,y+25,'计分数 / 计划数',25,GRAY)
    row(cols3,y+25,['v3p','直接法','MLP','v3o','GOFusion','可变＋检查','v3p','v3o','GOFusion'],25,BLUE,True)
    y+=53
    for j in range(10):
        if j<7:
            r={a:lookup[SCENES[j],a] for a in main+['adaptive']}
            name=TITLES[j].replace('long office household','long office')
            count=r['go']['views']+' / '+r['go']['planned']
        else:
            r={a:full[j-6,a] for a in main+['adaptive']}
            name=f'走廊   /   第 {j-6} 圈'
            count=str(r['go']['views'])+' / '+str(r['go']['views'])
        if not j%2:rect(50,y,2420,y+47,LIGHT)
        if j in (4,7):rect(50,y,2420,y+2,'#B5C9D3')
        word(70,y+24,name,26,INK,True)
        word(472,y+24,count,24,GRAY,False,'rm')
        row(cols3,y+24,[f"{float(r[a]['ok10_pct']):.4f}" for a in ('coupled','direct','mlp','surface','go','adaptive')]+
            [f"{float(r[a]['psnr']):.3f}" for a in ('coupled','surface','go')],27)
        y+=48
    y+=32
    word(64,y,'v3o 取原版固定相机组，同步复核另列。直接法与同参数 MLP 共享 v3p 求解器。外部 GOFusion 与旧版均从封存末图重读。',26,GRAY)
    word(64,y+41,'统一 640 × 480 查询。三折全局轨迹共用，不能从本表推断闭环定位改善或同算力下的优劣。',26,TEAL,True)
    if y+91>im.height:raise ValueError('bounds')
    return im.crop((0,0,2470,y+91))


if __name__=='__main__':
    result=table()
    result.save(OUT/'comparison.png')
    print(result.size)
    result.thumbnail((1350,2600))
    result.save(COR/'sheet.jpg',quality=94)
