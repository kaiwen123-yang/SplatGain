"""One results sheet from the verified public summaries, no hand-filled scores."""
from pathlib import Path
import os
from PIL import Image,ImageDraw
from experiments.v3l_film import label,read,TITLES,SCENES

ROOT=Path('results/v3q')
COR=Path(os.environ['COR'])
BLUE='#153F62'
INK='#10273B'
GRAY='#486373'
ACCENT='#006F65'
BAND='#DEEBF1'
MINT='#DBF5EB'
LIGHT='#F1F6F9'
WHITE='#FFFFFF'
RUST='#934222'
NAMES={'veto':'双帧支持  Transformer','vetomlp':'双帧支持  MLP','vetodirect':'双帧支持  直接法','joint':'v3q  条件 Transformer','direct':'直接联合优化','mlp':'同参数 MLP','coupled':'v3p  原主组',
       'adaptive':'v3p  可变配额','go':'GOFusion','plain':'常规融合','skip':'允许少写  Transformer',
       'skipmlp':'允许少写  MLP','skipdirect':'允许少写  直接法','fullstep':'直接采用完整步幅','blind':'仅按当前观测复核',
       'local':'关闭跨组注意力','additive':'关闭显式交互项','static':'固定求解精度','short':'仅第 4 步监督',
       'freeze':'冻结相机  Transformer','freezemlp':'冻结相机  MLP','freezedirect':'冻结相机  直接法',
       'sight':'切换检查  Transformer','sightmlp':'切换检查  MLP','sightdirect':'切换检查  直接法'}


def make():
    macro={(r['split'],r['arm']):r for r in read(ROOT/'macro.csv')}
    lap={(r['fold'],r['arm']):r for r in read(ROOT/'corridor.csv')}
    tum={(r['scene'],r['arm']):r for r in read(ROOT/'by_scene.csv')}
    loc={(r['localization'],r['arm']):r for r in read(ROOT/'relocalized.csv') if r['fold']=='0'}
    comp={(r['arm'],r['control']):r for r in read(ROOT/'paired.csv') if r['split']=='dev' and r['metric']=='ok10_pct'}
    cost=read(ROOT/'cost.csv')
    edits=read(ROOT/'decisions.csv')
    im=Image.new('RGB',(2500,6800),WHITE)
    canvas=ImageDraw.Draw(im)
    def word(x,y,t,size=28,c=INK,bold=False,anchor='lm'):
        label(canvas,(x,y),str(t),size,c,bold,anchor)
    def rect(x,y,r,b,c):canvas.rectangle((x,y,r,b),fill=c)
    def row(xs,y,items,n=28,c=INK,bold=False):
        for x,t in zip(xs,items,strict=True):word(x,y,t,n,c,bold,'rm')
    def band(name,note):
        nonlocal y
        rect(49,y,2451,y+54,BAND)
        word(70,y+27,name,30,BLUE,True)
        word(2423,y+27,note,25,GRAY,False,'rm')
        y+=55
    def shade(j,arm):
        if arm=='joint' or j%2==0:rect(49,y,2451,y+48,MINT if arm=='joint' else LIGHT)
        return ACCENT if arm=='joint' else INK
    def heading(name,xs,labels):
        nonlocal y
        word(70,y+24,name,27,INK,True)
        row(xs,y+24,labels,26,BLUE,True)
        y+=50
    rect(0,0,2500,208,INK)
    rect(64,47,75,159,'#68E3CD')
    word(108,73,'SplatGain v3q    /    相机修正、旧面与新增结构的条件收益',48,WHITE,True)
    word(108,147,'7 段 TUM RGB-D   ·   3 次整圈留出   ·   严格组每个成熟窗口初写 64 个 UID，撤销 16 个，保留 48 个',30,'#D1EBF0')
    word(2430,72,'IROS   /   2026.12.21',28,'#72E6CC',True,'rm')
    y=223
    x=[660,879,1090,1310,1504,1688,1893,2072,2255,2435]
    heading('方法与评估范围',x,['点数 / 万','10 cm 内 ↑','MAE ↓','截断 ↓','边缘 10 cm ↑','漏面 ↓','PSNR ↑','SSIM ↑','LPIPS ↓','误改 ↓'])
    def scores(split,items,limited=False):
        nonlocal y
        for j,a in enumerate(items):
            r=lap['0',('limit_' if limited else '')+a] if split=='lap' else macro[split,a]
            pt=float(r['geometry'])+float(r['colour']) if split=='lap' else float(r['points'])
            c=shade(j,a)
            word(70,y+24,NAMES[a],28,c,a=='joint')
            vals=[f'{pt/10000:.2f}']+[format(float(r[k]),f'.{m}f') for k,m in
              [('ok10_pct',5),('mae_cm',4),('capped_cm',4),('edge10_pct',3),('miss_pct',3),('psnr',4),('ssim',4),('lpips',4)]]
            vals.append('—' if split=='lap' else format(float(r['harm_pp']),'.4f'))
            row(x,y+24,vals,28,c,a=='joint')
            y+=49
        y+=13
    extra=('dev','veto') in macro and ('0','veto') in lap
    primary=['joint','direct','mlp','coupled','adaptive','go']
    cap=['skip','skipdirect','skipmlp']
    band('A     开发检验   /   fr1 四段','81 个查询    ·    学习组 3 个种子    ·    每段等权    ·    末尾三组只限制写入上限')
    scores('dev',primary+['plain']+cap)
    band('B     训练内回放   /   fr2 与 fr3 三段','224 个查询，206 个有参考    ·    不作为新地点证据')
    scores('training',primary+['plain','skip'])
    band('C     走廊整圈留出   /   主相机','共 1,158 个查询，含 6 次未定位    ·    同一路线    ·    学习种子 11')
    scores('lap',primary+cap)
    band('D     限点走廊   /   总计至多 125 万点','相同旧点准入，策略子点与无深度颜色层计入上限')
    scores('lap',['joint','direct','mlp','skip'],True)
    band('E     机制消融   /   fr1 四段','相同初始轨迹，内部修正及后续关联可出现差异')
    scores('dev',['fullstep','freeze','freezedirect','freezemlp','blind','additive','static','local','short'])
    band('F     主导贡献切换检查   /   事后追加','前 3 行为开发四段，后 3 行为三折走廊    ·    不替换主组')
    scores('dev',['sight','sightdirect','sightmlp'])
    scores('lap',['sight','sightdirect','sightmlp'])
    if extra:
        band('F2     上限预算追加对照   /   双帧一致才写入','前 3 行为开发四段，后 3 行为三折走廊    ·    允许完全不执行')
        scores('dev',['veto','vetodirect','vetomlp'])
        scores('lap',['veto','vetodirect','vetomlp'])
    word(65,y+18,'MAE 只计命中，截断误差将漏面计作 100 cm。深度单位 cm，PSNR 用 dB，正确率、漏面和相对常规融合的误改用 %。浅绿表示预设主组。',26,GRAY)
    word(65,y+56,'GOFusion 与两个 v3p 对照均从已封存地图重渲染。写入量用实际高斯行数衡量，未对齐全部计算开销。多列小数仅用于复核。',26,GRAY)
    y+=105
    band('G     配对差   /   fr1 四段','左侧减右侧的 10 cm 正确率    ·    以百分点计    ·    删场景或删帧后重算分母')
    cols=[1060,1295,1515,1955,2426]
    heading('比较双方',cols,['平均差','胜出场景','胜出种子','逐一删场景范围','逐一删帧范围'])
    pairs=[('joint','direct'),('joint','mlp'),('joint','coupled'),('joint','adaptive'),('joint','fullstep'),('joint','freeze'),
           ('joint','additive'),('skip','skipdirect'),('skip','skipmlp'),('sight','sightdirect'),('sight','sightmlp')]
    if extra:pairs.extend([('veto','vetodirect'),('veto','vetomlp')])
    for j,(a,b) in enumerate(pairs):
        r=comp[a,b]
        shade(j,'')
        words=NAMES[a]+'    /    '+NAMES[b]
        word(71,y+24,words,26)
        def ran(k):return f"{float(r[k+'_min']):+.5f}   至   {float(r[k+'_max']):+.5f}"
        d=float(r['improvement'])
        row(cols,y+24,[f'{d:+.5f}',r['scenes_won']+' / 4',r['seeds_won']+' / 3',ran('loo'),ran('loo_frame')],27,ACCENT if d>0 else RUST)
        y+=49
    y+=16
    band('H     实际写入和相机步幅   /   fr1 四段','去掉每段未成熟尾窗    ·    按成熟窗口归一化    ·    完整组与上限组分开看')
    cols=[789,1071,1335,1610,1885,2150,2430]
    heading('方法',cols,['初写 / 窗','保留 / 窗','子点 / 窗','完全不改 %','移动相机 %','缩短步幅 %','触顶 %'])
    for j,a in enumerate(['joint','direct','mlp','fullstep',*cap]+(['veto','vetodirect','vetomlp'] if extra else [])):
        q=[r for r in cost if r['split']=='dev' and r['arm']==a]
        def total(t):return sum(float(r[t]) for r in q)
        n=total('windows')-len(q)
        c=shade(j,a);word(70,y+24,NAMES[a],28,c,a=='joint')
        vals=[(total('writes')-total('tail_writes'))/n,total('mature')/n,(total('new')-total('tail_new'))/n,
              (total('empty')-total('tail_empty'))*100/n,total('moved')*100/n,total('reduced')*100/n,total('cap')*100/n]
        row(cols,y+24,[format(v,'.3f') for v in vals],27,c,a=='joint');y+=49
    y+=17
    band('I     固定末图，切换定位相机   /   三折汇总','三套相机使用相同查询及失败位置    ·    由另外两圈提供局部匹配')
    cols=[695,914,1129,1345,1562,1778,1993,2206,2430]
    heading('使用的封存地图',cols,['原定位 %','局部 %','双圈复核 %','原 MAE','局部 MAE','复核 MAE','原 PSNR','局部 PSNR','复核 PSNR'])
    for j,a in enumerate(primary+['skip']):
        c=shade(j,a);word(70,y+24,NAMES[a],28,c,a=='joint')
        row(cols,y+24,[format(float(loc[v,a][t]),'.4f') for t in ('ok10_pct','mae_cm','psnr') for v in ('original','local','guarded')],27,c,a=='joint')
        y+=49
    y+=28
    rect(49,y,2451,y+60,INK)
    word(70,y+30,'逐序列和逐圈',28,WHITE,True)
    word(1110,y+30,'10 cm 内正确率    /    %  ↑',28,WHITE,True,'mm')
    word(2107,y+30,'PSNR    /    dB  ↑',28,WHITE,True,'mm')
    y+=63
    cols=[674,892,1095,1295,1500,1712,1955,2195,2432]
    heading('计分数 / 计划数',cols,['v3q','直接法','MLP','v3p 主组','GOFusion','允许少写','v3q','v3p 主组','GOFusion'])
    for j in range(10):
        if j<7:
            d={a:tum[SCENES[j],a] for a in primary+['skip']}
            title=TITLES[j].replace('long office household','long office')
            detail=d['go']['views']+' / '+d['go']['planned']
        else:
            d={a:lap[str(j-6),a] for a in primary+['skip']}
            title=f'走廊   /   第 {j-6} 圈'
            detail=d['go']['views']+' / '+d['go']['views']
        shade(j,'')
        if j in (4,7):rect(49,y,2451,y+2,'#B5C9D3')
        word(70,y+24,title,26,INK,True);word(470,y+24,detail,24,GRAY,False,'rm')
        row(cols,y+24,[format(float(d[a]['ok10_pct']),'.4f') for a in ['joint','direct','mlp','coupled','go','skip']]+
            [format(float(d[a]['psnr']),'.3f') for a in ['joint','coupled','go']],27)
        y+=49
    y+=22
    word(65,y+16,'A 至 H 与逐序列区使用原始查询相机。I 区比较定位变化，不能把换相机的收益并入地图编辑的收益。',26,GRAY)
    word(65,y+57,'统一 640 × 480 查询。结果来自 D57 的离线实验，尚无独立轨迹真值、未见场地确认或板载同耗时结论。',26,ACCENT,True)
    if y+110>im.height:raise ValueError('bounds')
    return im.crop((0,0,2500,y+110))


if __name__=='__main__':
    result=make()
    result.save(ROOT/'comparison.png')
    print(result.size)
    result.thumbnail((1250,3400))
    for i,start in enumerate(range(0,result.height,900)):
        result.crop((0,start,result.width,min(start+900,result.height))).save(COR/f'panel{i}.jpg',quality=82)
