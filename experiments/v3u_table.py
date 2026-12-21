"""One table for the matched map experiment. All numbers read from the sealed CSV files."""
from statistics import mean
from PIL import Image,ImageDraw
from experiments.v3r_table import Sheet,WHITE,INK,BLUE,TEXT,ACCENT,RUST,num,sign,read,TITLES,SCENES
from experiments.v3u_forks import PUB

def table(name,*cols):
    records=read(PUB/f'{name}.csv')
    d={tuple(r[c] for c in cols):r for r in records}
    assert len(d)==len(records)
    return d

LABELS=dict(joint='v3u  联合 Transformer',snet='v3s  Transformer',tnet='v3t  Transformer',
    ddd='直接几何 DDD',pool='v3u  同参 MLP',go='GOFusion',analytic='八方案解析选择',
    isolated='单次干预监督',blind='去新增射线输入',noregret='去机会损失',local='去注意力',
    single='只放行单项编辑',no_undo='关闭追加回滚',force='强制选择替代',frequency='训练频次抽样',
    smlp='v3s  MLP',tmlp='v3t  MLP',fusion='普通融合',open='零门槛')
CORE=['joint','snet','tnet','ddd','pool','go']
EXTRA=['analytic','isolated','blind','noregret','local','single','no_undo','force','frequency']
def make():
    a=table('macro','split','arm')
    cases=table('scene','scene','arm')
    test=table('paired','split','arm','control','metric')
    pair=table('pair_summary','split','control','region')
    reg=table('region_summary','split','arm','region')
    cor=table('corridor','fold','arm')
    combo=table('combinations','split','h','follow')
    alloc=table('allocation','split','arm','h','follow')
    lost=table('foregone','split','h','follow')
    replay=table('revisit','fold','method','denom')
    cost=read(PUB/'cost.csv')
    count=read(PUB/'map_bytes.csv')
    result,=read(PUB/'verdict.csv')
    s=Sheet()
    s.page=Image.new('RGB',(2512,12000),WHITE)
    s.d=ImageDraw.Draw(s.page)
    s.rect(0,0,2512,288,INK)
    s.rect(54,46,10,100,'#6DE3C8')
    s.word(96,72,'SPLATGAIN     /     v3u       ·       IROS      /      RGB-D  3DGS',32,'#7FE1D2',True)
    s.word(95,145,'连续改图能否找回漏掉的修复？',54,WHITE,True)
    state='全部通过' if int(result['all_criteria']) else '未全部通过'
    s.word(2442,126,'预设判据   /   '+state,39,'#A4F1D4' if int(result['all_criteria']) else '#FFCB92',True,790,'rm')
    s.word(67,232,'7 段真实 TUM     /     3 个种子     /     3 折真实走廊     /     43,572,245 参数     /     64 行暂写、48 行保留     /     深度正确阈值 10 cm',29,'#C2DCED')
    s.y=305
    lab=LABELS
    def title(k,t,n):s.section(k+'    '+t,n)
    def full(k,split,arms):
        if split=='dev':title(k,'四段 fr1 开发集 · 持续末图','按种子再按场景等权。81 个有效查询。下表纠正、误改均以普通融合为参照。')
        else:title(k,'训练来源三段 · 仅作回放','206 个有效查询。fr2/desk 的 18 个缺参考查询不计分。')
        s.row(['方案','全图 % ↑','边缘 % ↑','纠正 % ↑','误改 % ↓','漏面 % ↓','MAE cm ↓','PSNR ↑','LPIPS ↓'])
        for j,v in enumerate(arms):
            r=a[split,v]
            s.row([lab[v]]+[num(r,f,5 if q<4 else 4) for q,f in enumerate(
                 ['ok10_pct','edge10_pct','fix_pp','harm_pp','miss_pct','mae_cm','psnr','lpips'])],j,v=='joint')
    full('A','dev',CORE+EXTRA+['fusion','smlp','tmlp'])
    title('B','主组相对各对照 · 正确率差','差值为百分点。每个对照 4 段 × 3 种子，重复种子不能视作新场地。')
    s.row(['v3u 减对照','平均差','配对胜','场景胜','种子胜','去一场景最小','去一帧最小','稳定领先'])
    for j,v in enumerate(['ddd','pool','snet','tnet','go']+EXTRA):
        r=test['dev','joint',v,'ok10_pct']
        s.row([lab[v],sign(r['improvement']),r['wins']+'/12',r['scenes_won']+'/4',r['seeds_won']+'/3',
              sign(r['loo_min']),sign(r['loo_frame_min']),'是' if int(r['stable']) else '否'],j,v in ('ddd','pool'))
    title('C','失分与修复分别计量','整图变化 = 新增纠正量 − 新增误改量。边缘和其余区域按各自分母计算。')
    s.row(['v3u 减对照','纠正差','误改差','边缘内差','非边缘内差','边缘全图贡献','非边缘贡献','非边缘误改差'])
    for j,v in enumerate(['snet','tnet','ddd','pool','isolated','noregret','single','no_undo']):
        edge=pair['dev',v,'edge']
        mid=pair['dev',v,'interior']
        s.row([lab[v],sign(test['dev','joint',v,'fix_pp']['improvement']),sign(-float(test['dev','joint',v,'harm_pp']['improvement'])),
               sign(edge['net_pp']),sign(mid['net_pp']),sign(edge['whole_pp'],6),sign(mid['whole_pp'],6),sign(mid['harm_delta_pp'],6)],j,j<2)
    title('D','目标像素能找回多少？','普通融合错、v3s 对、v3t 错。此处按场景与种子配对后合并像素计数，重复查询非独立。')
    s.row(['方案','边缘目标数','找回','找回率 %','非边缘目标数','找回','找回率 %','非边缘误改 %'])
    for j,v in enumerate(['joint','ddd','pool','go','isolated','noregret','no_undo','single']):
        e,m=(reg['dev',v,x] for x in ('edge','interior'))
        s.row([lab[v],e['lost_s_to_t'],e['regained'],num(e,'recovery_micro',2),
              m['lost_s_to_t'],m['regained'],num(m,'recovery_micro',2),num(m,'harm_pct',5)],j,v=='joint')
    full('E','training',CORE+['analytic'])
    title('F','七段真实序列 · 全图正确率 %','前四段为开发，后三段为训练来源。所有方法读出时钟相同。')
    s.row(['场景','视角','v3u','v3s','v3t','直接几何','同参 MLP','GOFusion','主组减直接'])
    for j,t in enumerate(SCENES):
        r=cases[t,'joint']
        s.row([TITLES[j],r['views']]+[num(cases[t,v],'ok10_pct',5) for v in CORE]+
              [sign(float(r['ok10_pct'])-float(cases[t,'ddd']['ok10_pct']))],j,j>=4)
    title('G','实际介入与撤回 · fr1','除解析组外每个方法共 582 个成熟窗口。撤回列仅统计额外撤回的组数。')
    s.row(['方案','成熟窗口','选择替代','组合次数','追加撤回','换入组','写入行','保留行','生成子点'])
    for j,v in enumerate(['joint','pool']+EXTRA):
        data=[r for r in cost if r['scene'] in SCENES[:4] and r['arm']==v]
        def total(key):return sum(int(r[key]) for r in data)
        s.row([lab[v],total('windows')-total('tail'),total('windows')-total('D'),sum(total(w) for w in ('LA','LB','AB','LAB')),
               total('extra_drop'),total('replacement'),total('writes'),total('retained'),total('new')],j,j==0)
    s.note('写入行与保留行包含末尾缺第二见证的窗口。组合为首步选择，复核时仍可撤回其中的编辑。')
    title('H','同一历史 · 第七步的首项干预','32 个 fr1 起点 × 3 种子。后续由固定 v3t 决策。相对同后续的首步 D，单位为百分点。')
    s.row(['方案','介入次数','第 5 步','第 7 步','等频重排','时机增益','正例','负例'])
    for j,v in enumerate(['joint','pool','isolated','blind','noregret','local','single','force','open']):
        x,y=(alloc['dev',v,h,'policy'] for h in ('5','7'))
        hits=lambda k:str(round(float(y[k])*int(y['n'])))
        s.row([lab[v],hits('active'),sign(x['gain_pp'],6),sign(y['gain_pp'],6),sign(y['matched_pp'],6),
               sign(y['allocation_pp'],6),hits('wins'),hits('losses')],j,v=='joint')
    title('I','为何错失收益 · 同一主组首项选择','上界按未来真值事后选择，部署不可用。排序损失 + 门槛损失 = 全部上界 − 实际收益。')
    s.row(['后续策略','主组收益','单项上界','全部上界','组合增益','排序损失','门槛损失','漏放正例'])
    for j,(v,name) in enumerate([('policy','v3t 连续选择'),('direct','直接法'),('isolated','仅普通融合'),('random','按次数随机')]):
        q=combo['dev','7',v]
        z=lost['dev','7',v]
        s.row([name,sign(z['benefit'],6),num(q,'single_upper',6),num(q,'upper',6),num(q,'combo_gain',6),
               num(z,'ranking',6),num(z,'gate',6),round(float(z['missed'])*int(z['n']))],j,j==0)
    title('J','真实走廊 · 三折合并','另一两圈构图。共 1,158 个视角，六次失定位保留。边缘、漏面和画质单列。')
    s.row(['完整 / 限点','平均万点','全图 %','边缘 %','MAE cm','漏面 %','过近 %','PSNR','LPIPS'])
    for j,v in enumerate(CORE+['limit_'+t for t in CORE[:5]]):
        r=cor['0',v]
        s.row([('限点  ' if v.startswith('limit_') else '')+lab[v.removeprefix('limit_')],f"{float(r['points'])/1.e4:.2f}"]+
            [num(r,f,6 if i<2 else 5) for i,f in enumerate(['ok10_pct','edge10_pct','mae_cm','miss_pct','close_pct','psnr','lpips'])],j,v in ('joint','limit_joint'))
    title('K','逐折差异 · 10 cm 正确率 %','全图差换算到有效参考像素。每折固定学习种子 11，完整和限点分开。')
    s.row(['条件','查询','v3u','v3s','v3t','直接几何','同参 MLP','净增对直接','净增对 MLP'],first=390)
    for j in range(6):
        fold=str(j%3+1)
        prefix='limit_' if j>=3 else ''
        r=cor[fold,prefix+'joint']
        def delta(name):return f"{round((float(r['ok10_pct'])-float(cor[fold,prefix+name]['ok10_pct']))*float(r['valid'])/100):+,}"
        s.row([('限点' if prefix else '完整')+'  /  '+fold,r['views']]+[num(cor[fold,prefix+v],'ok10_pct',6) for v in CORE[:5]]+
            [delta('ddd'),delta('pool')],j,False,390)
    title('L','重访后的选择性重放','相对同源全重算的平均中心差越小越好。覆盖率只指来源关联发生变化的行。')
    s.row(['重算比例','随机 mm','运动 mm','加来源 mm','随机覆盖 %','运动覆盖 %','加来源覆盖 %','加来源最大 cm'])
    for j,k in enumerate(('8','4','2')):
        q=[replay['0',v,k] for v in ('uniform','motion','support')]
        s.row(['1 / '+k]+[num(r,'mae_mm') for r in q]+[num(r,'coverage_pct',2) for r in q]+[num(q[-1],'max_cm',2)],j,k=='4')
    title('M','地图交付与更新权重 · 每折均值','十进制 MB。存储文件不等同于峰值内存或相同计算量。')
    s.row(['方案','地图主体 MB','背景 MB','地图合计 MB','更新权重 MB','地图格式'])
    for j,v in enumerate(('joint','ddd','limit_joint','limit_ddd','go')):
        rows=[r for r in count if r['arm']==v]
        assert len(rows)==3
        s.row([('限点  ' if v.startswith('limit_') else '')+lab[v.removeprefix('limit_')]]+
           [f"{mean(float(r[key]) for r in rows)/1.e6:.3f}" for key in ('geometry_bytes','background_bytes','delivered_map_bytes','update_weight_bytes')]+[rows[0]['format']],j,v=='joint')
    title('N','相同随机初始张量 · 七段补充对照','取消 v3t 初始化。每个种子两种网络的初始参数和数据次序匹配，三种子分开拟合。')
    cold=table('cold_macro','split','arm')
    s.row(['条件','全图 %','边缘 %','纠正 %','误改 %','MAE cm','漏面 %','PSNR','LPIPS'])
    for j,(split,arm) in enumerate([(q,z) for q in ('dev','training') for z in ('joint','pool')]):
        row=cold[split,arm]
        s.row([('开发' if split=='dev' else '训练来源')+(' · Transformer' if arm=='joint' else ' · MLP')]+
            [num(row,f,5) for f in ('ok10_pct','edge10_pct','fix_pp','harm_pp','mae_cm','miss_pct','psnr','lpips')],j,arm=='joint')
    title('O','换用 v3u 处理首步之后的交易','种子 11 开发起点。后续都由 v3u 决策。第 11 与 15 步只计算仍有足够帧的起点。')
    v=table('endogenous_summary','split','arm','h')
    s.row(['后续读出','起点数','首步 v3u','首步 MLP','首步无追加撤回','v3u 正例','v3u 负例','改用 v3t 后续'])
    for j,h in enumerate(('5','7','11','15')):
        row=v['dev','joint',h]
        s.row(['第 '+h+' 步',row['n']]+[sign(v['dev',arm,h]['gain_pp'],6) for arm in ('joint','pool','no_undo')]+
            [row['wins'],row['losses'],sign(row['prior_gain_pp'],6) if row['prior_gain_pp'] else '未测'],j,j==1)
    title('P','场景敏感性与深度阈值','主组减对照，单位为百分点。对四场景枚举有放回重采样，区间仅为描述统计。')
    tol=table('tolerance','split','metric','control')
    s.row(['阈值','对直接法','2.5% 分位','97.5% 分位','对 MLP','2.5% 分位','97.5% 分位','对 v3t'])
    for j,d in enumerate((2,5,10,20,50,100)):
        name='ok'+str(d)+'_pct'
        s.row([str(d)+' cm']+[sign(tol['dev',name,v][k]) for v in ('ddd','pool') for k in ('shift_pp','lo_scene_pp','hi_scene_pp')]+
              [sign(tol['dev',name,'tnet']['shift_pp'])],j,d==10)
    title('Q','离边缘多远仍在受影响？','四段开发。贡献按整幅图有效像素折算，其他各列在本区域内计算，单位为百分点。')
    dist=table('distance','split','control','band')
    s.row(['像素范围','占比 %','对 v3s','贡献','对 v3t','贡献','对直接法','贡献','对 MLP','贡献'])
    for j,(band,name) in enumerate([('edge','边缘'),('within4','非边缘  ≤ 4 px'),('four_to_sixteen','4 < 距离 ≤ 16 px'),('beyond16','距离 > 16 px')]):
        s.row([name,num(dist['dev','ddd',band],'share_pct',3)]+[sign(dist['dev',bandkey,band][col],5)
            for bandkey in ('snet','tnet','ddd','pool') for col in ('rate_pp','whole_pp')],j)
    title('R','追加探索 · 同一状态只改变一项','已看过短期诊断。每个起点比较十二对相邻组合，结合两种后续策略监督。此处不更换主组。')
    pairwise=table('contrast_macro','split','arm')
    s.row(['条件','全图 %','边缘 %','纠正 %','误改 %','MAE cm','漏面 %','PSNR','LPIPS'])
    for j,(split,arm) in enumerate([(q,z) for q in ('dev','training') for z in ('joint','pool')]):
        row=pairwise[split,arm]
        s.row([('开发' if split=='dev' else '训练来源')+(' · Transformer' if arm=='joint' else ' · MLP')]+
            [num(row,f,5) for f in ('ok10_pct','edge10_pct','fix_pp','harm_pp','mae_cm','miss_pct','psnr','lpips')],j,arm=='joint')
    title('S','旧修复归因 · 对照也找回了多少？','目标集合与 D 区相同。仅主组减仅对照为净变化。种子之间目标集合不同，合计按像素加权。')
    s.row(['对照  /  种子','介入次数','目标数','都找回','仅主组','仅对照','都没找回','净变化','主组找回 %'])
    for j,r in enumerate(read(PUB/'recovery.csv')):
        key=('直接几何' if r['control']=='ddd' else '同参 MLP')+'    /    '+('合计' if r['seed']=='0' else r['seed'])
        s.row([key,r['activated']+'/'+r['windows']]+[f"{int(r[k]):,}" for k in ('target','both','only_joint','only_control','neither')]+
            [f"{int(r['net']):+,}",num(r,'recovery_micro',3)],j,r['seed']=='0')
    title('T','事后复测 · 去机会损失后的等条件对照','原序比较使用相同目标的 MLP。重排只换批次次序，保留原初值。开发场地已知，不能反选主组。')
    rep=table('repeat_macro','split','arm')
    rpt=table('repeat_paired','split','arm','control','metric')
    s.row(['架构  /  批次顺序','全图 %','边缘 %','非边缘误改 %','介入次数','对直接差','相对直接胜','训练来源 %'])
    for j,(key,name) in enumerate([('base_t','Transformer  原序'),('base_m','同损失 MLP  原序'),
                                    ('shuffle_t','Transformer  重排'),('shuffle_m','同损失 MLP  重排')]):
        r=rep['dev',key]
        v=rpt['dev',key,'ddd','ok10_pct']
        s.row([name,num(r,'ok10_pct',5),num(r,'edge10_pct',5),num(r,'interior_harm',5),r['activated']+'/582',
               sign(v['improvement']),v['wins']+'/12',num(rep['training',key],'ok10_pct',5)],j,j%2==0)
    s.row(['同损失 T 减 MLP','均值差','配对胜','场景胜','种子胜','去一场景最小','去一帧最小','稳定领先'])
    for j,(prefix,name) in enumerate([('base','原序'),('shuffle','重排')]):
        r=rpt['dev',prefix+'_t',prefix+'_m','ok10_pct']
        s.row([name,sign(r['improvement']),r['wins']+'/12',r['scenes_won']+'/4',r['seeds_won']+'/3',
               sign(r['loo_min']),sign(r['loo_frame_min']),'是' if int(r['stable']) else '否'],j)
    s.note('外部系统采用原生建图。只核对封存条件下的地图质量，本轮没有独立新场地、机器人运行或 Orin NX 耗时功耗结论。')
    s.note('来源     SplatGain  /  results/v3u      ·      10 cm 以内含边界，漏面计错。其余消融和逐种子复核见公开 CSV。')
    assert s.y+40<s.page.height
    s.page.crop((0,0,2512,s.y+40)).save(PUB/'comparison.png',optimize=True)
    print('table',2512,s.y+40)
if __name__=='__main__':
    import os,time
    from pathlib import Path
    from experiments.v3u_thresholds import run
    for key in ('cold','follow','distance','contrast','repeat'):
        path=Path(os.environ['BASE'])/f'log/{key}.exit'
        while not path.is_file():time.sleep(5)
        if path.read_text().strip()!='0':raise ValueError(key)
    run()
    make()
