"""One continuous high resolution comparison sheet sourced entirely from CSV receipts."""
from pathlib import Path
from statistics import mean
import os
from PIL import Image,ImageDraw
from experiments.v3l_film import read,font,SCENES,TITLES,label

PUB=Path(__file__).resolve().parents[1]/'results/v3r'
COR=Path(os.environ['COR'])
INK='#10273B'
TEXT='#334F64'
LIGHT='#F1F6F9'
BAND='#DBE9F0'
BLUE='#123F64'
ACCENT='#006B62'
MINT='#DBF3E9'
RUST='#913D2B'
WHITE='#FFFFFF'
NAMES=dict(ttt='v3r  Transformer',joint='v3q  Transformer',ddd='直接优化 · 新求解器',mmm='同参 MLP · 新求解器',
           mlp='同参 MLP · 旧求解器',direct='直接优化 · 旧求解器',go='GOFusion',plain='常规融合')


class Sheet:
    def __init__(self):
        self.page=Image.new('RGB',(2512,9400),WHITE)
        self.d=ImageDraw.Draw(self.page)
        self.y=0

    def rect(self,x,y,w,h,c):self.d.rectangle((x,y,x+w-1,y+h-1),fill=c)

    def word(self,x,y,t,size=29,col=INK,bold=False,width=2300,align='lm'):
        size0=size
        t=str(t)
        while self.d.textlength(t,font=font(size,bold))>width:size-=1
        if size<min(21,size0):raise ValueError((t,size,width))
        label(self.d,(x,y),t,size,col,bold,align)

    def section(self,title,note):
        self.y+=22
        self.rect(46,self.y,2420,65,BAND)
        self.rect(46,self.y,8,65,ACCENT)
        self.word(74,self.y+32,title,32,BLUE,True,1040)
        self.word(2440,self.y+32,note,26,TEXT,False,1290,'rm')
        self.y+=68

    def row(self,items,j=-1,highlight=False,first=482):
        h=54 if j<0 else 51
        col=BLUE if j<0 else ACCENT if highlight else INK
        self.rect(46,self.y,2420,h,MINT if highlight else LIGHT if j%2==0 else WHITE)
        self.word(72,self.y+h//2,items[0],28,col,j<0 or highlight,first-44)
        step=(2388-first)/(len(items)-1)
        for k,t in enumerate(items[1:],1):
            self.word(int(46+first+step*k),self.y+h//2,t,26 if j<0 else 28,col,j<0 or highlight,step-12,'rm')
        self.y+=h

    def note(self,t):
        self.word(70,self.y+25,t,25,TEXT)
        self.y+=48


def lookup(name,*keys):
    q=read(PUB/(name+'.csv'))
    d={tuple(r[k] for k in keys):r for r in q}
    assert len(q)==len(d)
    return d


def num(r,k,d=4):return f'{float(r[k]):.{d}f}'


def sign(x,d=5):return f'{float(x):+.{d}f}'


def make():
    macro=lookup('macro','split','arm')
    scene=lookup('by_scene','scene','arm')
    cor=lookup('corridor','build','arm','readout','fold')
    cov=lookup('coverage','arm')
    test=lookup('paired','split','arm','control','metric')
    loops=lookup('loop','held','method')
    gate=lookup('gate','held')
    effects={f:lookup('effects'+f,'scope','other','metric') for f in ('','_folds','_h4','_h8')}
    decomp=lookup('decomposition','fold','arm','metric')
    costs=read(PUB/'cost.csv')
    blocks=read(PUB/'decisions.csv')
    s=Sheet()
    s.rect(0,0,2512,228,INK)
    s.rect(54,49,11,126,'#55D9BC')
    s.word(98,72,'SplatGain    /    v3r       同一条轨迹下，地图改善了多少？',51,WHITE,True)
    s.word(99,143,'三圈走廊 · 七段 TUM RGB-D · 同费用交叉消融          |          数据源为 D57 完整封存场，浅绿标出预设主组',31,'#A9D8DE')
    s.word(99,193,'10 cm 正确率越高越好。误差、漏面、过近及 LPIPS 越低越好。差值按前者减后者计算，百分比之差用百分点。',25,'#D6E4ED')
    s.y=238
    def table(title,note,rows):
        s.section(title,note)
        s.row(['条件与更新器','点数 / 万','10 cm %','边缘 %','MAE / cm','漏面 %','过近 %','PSNR / dB','SSIM','LPIPS'])
        for j,(name,r,hi) in enumerate(rows):
            count=float(r.get('geometry',r.get('points',0)))+float(r.get('colour',r.get('extra_points',0)))
            s.row([name,f'{count/1.e4:.2f}',num(r,'ok10_pct',5),num(r,'edge10_pct'),num(r,'mae_cm'),
                  num(r,'miss_pct'),num(r,'close_pct') if 'close_pct' in r else '—',num(r,'psnr'),num(r,'ssim',5),num(r,'lpips',5)],j,hi)
    def a(b,k,m='X1'):return cor[b,k,m,'0']
    table('A    整圈留出 · 分离读出相机和地图','3 折合并有效深度像素，1,158 个查询中 6 个定位失败仍计分',[
          ('原图 · 原定位',a('P0','joint','X0'),False),('原图 · v3q 局部定位',a('P0','joint','L0'),False),
          ('原图 · 修订图定位',a('P0','joint','G1'),False),('原图 · v3r 局部定位',a('P0','joint'),False),
          ('重建 · 原定位',a('P1','joint','X0'),False),('重建 · v3q 局部定位',a('P1','joint','L0'),False),
          ('重建 · v3r 局部定位',a('P1','joint'),True)])
    s.note('A 组固定 v3q 更新器。下表 B 固定修订建图轨迹和 v3r 局部读出相机。所有走廊学习组使用种子 11。')
    heads=['joint','ttt','direct','ddd','mlp','mmm','go']
    table('B    修订轨迹重建 · 相同新定位','三次整圈留出，点数取三张地图均值，颜色层也计入',[(NAMES[k],a('P1',k),k=='ttt') for k in heads])
    table('C    同一输入 · 限点检查','SplatGain 每折最多 125 万点。GOFusion 保留原配置，点数单列',[(NAMES[k],a('P1','limit_'+k if k!='go' else k),k=='ttt') for k in heads])
    table('D    三圈连续建图 · 同路段读出','同一张地图写入 3,474 帧，检查 1,158 个相邻时刻，不能用作整圈留出成绩',
          [(NAMES[k],cov[k,],k=='ttt') for k in heads])
    s.section('E    逐圈检查与来源分解','每行都是 10 cm 正确率。前四列为百分比，后四列为百分点')
    s.row(['路段与方法','原图原定位','原图新定位','重建原定位','重建新定位','仅改相机','仅重建','交互项','新定位下重建'])
    seq=[('joint',str(i)) for i in [1,2,3,0]]+[(k,'0') for k in ['direct','mlp','go']]
    for j,(k,n) in enumerate(seq):
        r=decomp[n,k,'ok10_pct']
        title=('第 '+n+' 圈' if n!='0' else '三折合并')+' · '+dict(joint='v3q',direct='直接法',mlp='MLP',go='GOFusion')[k]
        s.row([title]+[num(cor[b,k,m,n],'ok10_pct',5) for b in ['P0','P1'] for m in ['X0','X1']]
              +[sign(r[t]) for t in ('only_camera','only_rebuild','interaction','rebuild_at_new')],j,n=='0' and k=='joint')
    s.note('交互项等于重建在新定位下的增益减去原定位下的增益。相机与地图同时变化时，只看最终差值会混淆两种贡献。')
    table('F    TUM · 开发回归','fr1 四场景等权，学习方法先平均 11、29、47 三种子，直接法单次',[(NAMES[k],macro['dev',k],k=='ttt') for k in heads+['plain']])
    table('G    TUM · 训练来源回放','fr2 与 fr3 三场景等权，单独报告，不能用于新场景泛化结论',[(NAMES[k],macro['training',k],k=='ttt') for k in heads+['plain']])
    s.section('H    七段 TUM 和三次整圈留出','10 cm 正确率用 %，最后两列为 v3r 的百分点差。走廊共用新建图和新定位。')
    s.row(['序列','v3q','v3r','直接优化','同参 MLP','GOFusion','减直接法','减 MLP'])
    for j,title in enumerate(TITLES+['走廊 · 第 1 圈','走廊 · 第 2 圈','走廊 · 第 3 圈']):
        def score(k):
            r=scene[SCENES[j],k] if j<7 else cor['P1',k,'X1',str(j-6)]
            return float(r['ok10_pct'])
        s.row([title]+[f'{score(k):.5f}' for k in ('joint','ttt','ddd','mmm','go')]+[sign(score('ttt')-score(k)) for k in ('ddd','mmm')],j)
    s.section('I    预设检验 · 开发四段','差值为 v3r 减各对照，按百分点。逐场景、逐种子与删除单个查询重新计算。')
    s.row(['对照','均差','场景胜数','种子胜数','去 desk2','去一场景最小','去一帧最小','去一帧最大','通过'])
    for j,k in enumerate(('ddd','mmm','joint','go')):
        r=test['dev','ttt',k,'ok10_pct']
        s.row([NAMES[k],sign(r['improvement']),r['scenes_won']+' / 4',r['seeds_won']+' / 3']+[sign(r[x]) for x in
            ('no_desk2','loo_min','loo_frame_min','loo_frame_max')]+['是' if int(r['stable']) else '否'],j)
    s.section('J    三个部件各贡献多少','数字为百分点。对三个部件的六种交换顺序取平均，最后三列相加等于总差。')
    s.row(['数据与对照','对照','全 Transformer','总差','位置及复核','同费用动作','连续求解参数'])
    j=0
    for f,title in [('', 'TUM 开发 · 末图'),('_h4','同历史 · 第 4 帧'),('_h8','同历史 · 第 8 帧'),('_folds','整圈留出 · 重建')]:
        for c in 'dm':
            r=effects[f]['fold0' if f=='_folds' else 'dev',c,'net_pp' if f.startswith('_h') else 'ok10_pct']
            s.row([title+' / '+('直接法' if c=='d' else 'MLP'),num(r,'baseline',6),num(r,'full',6)]
                  +[sign(r[k],6) for k in ('change','location_review','same_cost_action','precision')],j)
            j+=1
    s.note('第 4、8 帧是同一融合历史上单次编辑相对不编辑的净收益。末图中每步重新关联，包含历史变化。两类数值分开解释。')
    s.section('K    可见性切换与再求解','统计复核后的求解。TUM 为三种子合计，直接法单次。走廊按三折相加。')
    s.row(['方法','成熟窗口','主导更替','显隐切换','再求解','接受','接受率 %','旧组耦合','子点耦合'])
    for j,(kind,k) in enumerate((t,a) for t in ['dev','training','corridor'] for a in ('ttt','ddd','mmm')):
        q=([r for r in costs if r['split']==kind and r['arm']==k] if kind!='corridor' else
           [r for r in blocks if r['fold']!='all' and r['arm']==k])
        def tot(t):return int(sum(float(r[t]) for r in q))
        nm={'dev':'开发','training':'训练来源','corridor':'走廊'}[kind]+' · '+{'ttt':'v3r','ddd':'直接法','mmm':'MLP'}[k]
        win=tot('blocks') if kind=='corridor' else tot('windows')-tot('tail')
        s.row([nm,f'{win:,}']+[f'{tot(t):,}' for t in ('changed_owner','toggle','relinearized','refined')]
                +[f"{100*tot('refined')/max(1,tot('relinearized')):.2f}"]+[f'{tot(t):,}' for t in ('old_coupled','child_coupled')],j)
    s.section('L    只替换复核器 · 整圈留出','锁定 Transformer 的位置、动作、初始写入和二次求解参数。三折均在新定位下评分。')
    review=lookup('review','arm','fold')
    offers=read(PUB/'review_budget.csv')
    s.row(['复核器','暂存负信号','保留负信号','保留行数','10 cm %','边缘 %','MAE / cm','PSNR / dB','LPIPS'])
    for j,(k,a,name) in enumerate([('native','ttt','Transformer'),('reviewd','reviewd','直接复核'),('reviewm','reviewm','MLP')]):
        r=review[a,'0']
        q=[v for v in offers if v['arm']==k]
        s.row([name]+[f'{int(sum(float(v[t]) for v in q)):,}' for t in ('offered_negative','negative_kept','retained')]
              +[num(r,t,5) for t in ('ok10_pct','edge10_pct','mae_cm','psnr','lpips')],j,k=='native')
    s.note('负信号是两次局部观测下估计的收益为负，单位为编辑组。最终正确率由留出圈像素计算，二者不能互相替代。')
    s.section('M    闭环 · 每折五个时间块','平移残差中位数和第 90 百分位均用厘米，分别以斜线分隔。此处没有独立真值。')
    s.row(['留出圈','不接续','加接续','再加表面','保护原匹配','内部验证接续','选接续块数'])
    for j,n in enumerate('123'):
        def pair(q):return ' / '.join(f'{100*float(q[k]):.2f}' for k in ('median_m','p90_m'))
        s.row(['第 '+n+' 圈']+[pair(loops[n,k]) for k in ('graph','seam','surface','protected')]+[pair(gate[n,]),gate[n,]['accepted']+' / 5'],j)
    s.note('各方法共享允许输入与评价相机。SplatGain 成熟窗口初写 64 行，复核保留 48 行。外部基线保留原优化过程，未比较同机时延或功耗。')
    s.note('MAE 按有深度命中的像素计算，10 cm 正确率按所有有效参考计算。TUM 明细中另列未提供参考位姿的帧，变更范围和原始计数见 CSV。')
    assert s.y<9250
    s.rect(0,s.y+12,2512,85,INK)
    s.word(70,s.y+55,'SplatGain    /    v3r         ·         RGB-D  3D Gaussian Splatting         ·         D57         ·         2026-12-21',28,WHITE,True)
    out=s.page.crop((0,0,2512,s.y+97))
    out.save(PUB/'comparison.png',optimize=True)
    for j,t in enumerate(range(0,out.height,1740)):
        q=out.crop((0,t,out.width,min(t+1740,out.height)))
        q.resize((1256,q.height//2)).save(COR/f'preview_table{j}.jpg',quality=91)
    print('table',out.size,flush=True)


if __name__=='__main__':make()
