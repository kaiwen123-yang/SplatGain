"""One full-resolution comparison sheet. All values come from sealed tables."""
from experiments.v3r_table import Sheet, WHITE, INK, num, sign, read, TITLES, SCENES
from experiments.v3t_forks import PUB

def table(name,*cols):
    data=read(PUB/f'{name}.csv')
    t={tuple(r[c] for c in cols):r for r in data}
    assert len(t)==len(data)
    return t

def make():
    a=table('macro','split','arm')
    cases=table('scene','scene','arm')
    test=table('paired','split','arm','control','metric')
    e=table('edge_summary','split','control','region')
    c=table('corridor','fold','arm')
    h=table('assignment','split','arm','h')
    loop=table('loop','fold','method')
    replay=table('local_replay','fold','method')
    profile=read(PUB/'cost.csv')
    plans=read(PUB/'decisions.csv')
    s=Sheet()
    s.rect(0,0,2512,220,INK)
    s.rect(52,45,10,128,'#69DEBC')
    s.word(92,72,'SplatGain    /    v3t       选择何时介入，能否保住边缘并减少误改？',50,WHITE,True)
    s.word(95,138,'七段 TUM RGB-D  ·  三折走廊重访    |    绿色标示预设主组。所有差值以百分点计，预设主指标为整图 10 cm 正确率。',30,'#A9D8DE')
    s.word(95,188,'漏面计入主分母。命中 MAE、过近、漏面与 LPIPS 越低越好。查询帧和参考边缘均不参加推理。',25,'#D6E4ED')
    s.y=230
    names={'selective':'v3t 选择介入','pool':'v3t 同参 MLP','ddd':'直接几何优化','anchor':'直接法复算','plain':'去关系消息',
          'snet':'v3s 条件更新','smlp':'v3s 同参 MLP','go':'GOFusion','ttt':'v3r Transformer','open':'零门槛',
          'noedge':'去额外边缘特征','local':'去跨组注意力','short':'仅第四步','force':'总选替代方案','frequency':'训练频次对照',
          'fusion':'普通融合'}
    def full(title,note,rows):
        s.section(title,note)
        s.row(['方法','高斯 / 万','10 cm %','边缘 %','MAE / cm','漏面 %','过近 %','PSNR / dB','SSIM','LPIPS'])
        for j,(v,r) in enumerate(rows):
            s.row([names[v],f"{float(r['points'])/1.e4:.2f}",num(r,'ok10_pct',5),num(r,'edge10_pct',5),
                   num(r,'mae_cm'),num(r,'miss_pct'),num(r,'close_pct'),num(r,'psnr'),num(r,'ssim',5),num(r,'lpips',5)],j,v=='selective')
    arms=['selective','ddd','pool','snet','smlp','go','ttt','fusion','force','open','frequency','noedge','plain','local','short']
    full('A    从空图持续建图 · fr1 四段开发集','81 个有参考的独立查询位置。先按种子平均，再按场景等权。',[(v,a['dev',v]) for v in arms])
    s.section('B    主组相对对照的整体稳定性','同时优于直接法与同参 MLP 才通过。配对胜数为描述统计。')
    s.row(['主组减对照','均值差','配对胜','场景胜','种子胜','去 desk2','去一场景最小','去一帧最小','单项通过'])
    for j,v in enumerate(['ddd','pool','snet','open','force','frequency','noedge','local','plain','short']):
        r=test['dev','selective',v,'ok10_pct']
        s.row([names[v],sign(r['improvement']),r['wins']+'/12',r['scenes_won']+'/4',r['seeds_won']+'/3',
               sign(r['no_desk2']),sign(r['loo_min']),sign(r['loo_frame_min']),'是' if int(r['stable']) else '否'],j)
    s.section('C    边缘收益与非边缘误改','正号代表正确率上升。末列为相同普通融合基准的非边缘误改率差，负值更好。')
    s.row(['主组减对照','边缘占比 %','边缘内增益','非边缘内增益','边缘全图贡献','其余全图贡献','非边缘误改差'],first=540)
    for j,(split,key) in enumerate([(q,z) for q in ('dev','training') for z in ('anchor','snet','pool','force','frequency')]):
        x,y=e[split,key,'edge'],e[split,key,'interior']
        name=('开发' if split=='dev' else '训练来源')+' · '+names[key]
        s.row([name,num(x,'pixel_pct',3),sign(x['net_pp']),sign(y['net_pp']),sign(x['whole_pp'],6),sign(y['whole_pp'],6),
               sign(y['harm_delta_pp'],6)],j,False,540)
    s.note('相邻有效深度相差超过 10 cm 的像素记为边缘。各区域先用每段全图分母计算贡献，再等权汇总。')
    full('D    训练来源三段','206 个有效查询。fr2/desk 另有 18 个查询缺参考位姿。',[(v,a['training',v]) for v in arms[:8]])
    s.section('E    七段真实序列 · 全图正确率 %','fr1 只作开发，后三段用于训练。外部基线沿用自身分配规则。')
    s.row(['场景','有效查询','v3t','直接法','MLP','v3s','GOFusion','主组减直接','主组减 v3s'])
    for j,t in enumerate(SCENES):
        r=cases[t,'selective']
        diff=lambda z:float(r['ok10_pct'])-float(cases[t,z]['ok10_pct'])
        s.row([TITLES[j],r['views']]+[num(cases[t,v],'ok10_pct') for v in arms[:4]+['go']]+[sign(diff('ddd')),sign(diff('snet'))],j)
    s.section('F    同历史八个方案 · 单次干预','160 × 120 全幅低分辨率后视。保留相同方案频次和合法性，比较重新分配的期望。')
    s.row(['方法','介入 / 96','第四步','第八步','第八步重排','第八步净选择','第八步上界','边缘第八步','非边缘第八步'])
    for j,v in enumerate(['selective','pool','force','open','noedge','plain','local','short']):
        x,y=h['dev',v,'4'],h['dev',v,'8']
        s.row([names[v],y['active'],sign(x['net_pp'])]+[sign(y[k]) for k in ('net_pp','permuted_pp','selection_pp','oracle_pp','edge_pp','interior_pp')],j,j==0)
    s.note('上界事后读取同历史全部分支，不能用于在线推理。96 = 4 个开发序列 × 8 个起点 × 3 个种子。')
    s.section('G    何时介入 · 真实持续运行','D 表示维持直接方案。尾窗单列在原始账本。本表介入数剔除尾窗。')
    s.row(['方法','完整窗口','介入数','介入率 %','换位置 L','换动作 A','B 或 BP','只改精度 P','负信号留存'])
    for j,v in enumerate(['selective','pool','force','open','frequency','noedge','plain','local','short']):
        q=[r for r in profile if r['scene'].startswith('1_') and r['arm']==v]
        total=lambda name:sum(int(z[name]) for z in q)
        n=total('windows')-total('tail')
        act=total('windows')-total('D')
        s.row([names[v],n,act,f'{100*act/n:.2f}',total('L'),total('A'),total('B')+total('BP'),total('P'),total('negative_kept')],j,j==0)
    board=['selective','ddd','pool','snet','smlp','noedge','force','frequency']
    full('H    三折整圈留出 · 完整场','固定建图 P1 和读出 X1。1,158 个查询，六个未定位仍计入。',[(v,c['0',v]) for v in board+['go']])
    full('I    含颜色层总计不超过 125 万点','最终数量与编辑预算不等于相同时间、统一内存或功耗。',[(v,c['0','limit_'+v]) for v in board])
    s.section('J    走廊逐折正确像素净变化','差值为主组正确像素个数减相同相机下的对照组，不是百分点。')
    s.row(['场条件','有效参考','10 cm %','减直接法','减同参 MLP','减 v3s','减无边缘组','减强制介入'])
    for prefix in ('','limit_'):
        for idx,n in enumerate(['1','2','3','0']):
            x=c[n,prefix+'selective']
            count=float(x['valid'])
            def gap(v):return round(count*(float(x['ok10_pct'])-float(c[n,prefix+v]['ok10_pct']))/100)
            lab=('限点' if prefix else '完整')+(' · 合并' if n=='0' else ' · 第 '+n+' 圈')
            s.row([lab,f'{count:,.0f}',num(x,'ok10_pct',5)]+[f'{gap(v):+,}' for v in ('ddd','pool','snet','noedge','force')],idx,n=='0')
    s.section('K    竞争接续与受影响表面','时间块留出，仅报告相对匹配残差。左侧四列为平移中位数 cm，非绝对定位误差。')
    s.row(['留出圈','原选择','加表面','保护接续','簇内代表','表面 P90 cm','表面 20 cm 内 %','匹配数'])
    for i in ('1','2','3'):
        r=loop[i,'surface']
        s.row(['第 '+i+' 圈']+[f"{100*float(loop[i,z]['median_m']):.2f}" for z in ('chosen','surface','locked','medoid')]
             +[f"{100*float(r['p90_m']):.2f}",num(r,'pct20',2),r['checked']],int(i))
    s.section('L    迟到修订 · 重算四分之一来源行','对照为相同来源全部重算的中心，度量局部重放近似误差。')
    s.row(['重放方式','来源行','重新关联','平均差 mm','超过 1 cm','变化覆盖 %'])
    for j,(key,name) in enumerate([('frozen','保持原归属'),('uniform','同额随机'),('motion','按位姿变化')]):
        r=replay['0',key]
        s.row([name,r['rows'],r['refolded'],num(r,'mae_mm',5),r['over_1cm'],num(r,'coverage_pct',3)],j)
    ext=table('extended','split','scope','arm','h')
    s.section('M    后视跟踪 · 有完整 32 步的相同起点','仅改变观测时距，不再拟合模型。相对直接法的全幅低分辨率正确率差。')
    s.row(['策略','起点数','第四步','第八步','第十六步','第三十二步','32 步边缘','32 步非边缘'])
    for j,v in enumerate(['selective','pool','force','open']):
        get=lambda h:ext['dev','balanced32',v,str(h)]
        last=get(32)
        s.row([names[v],last['starts']]+[sign(get(h)['net'],6) for h in (4,8,16,32)]
              +[sign(last['edge'],6),sign(last['interior'],6)],j,j==0)
    dist=table('distance','split','control','band')
    s.section('N    误差分布 · 距离参考边缘多远','追加诊断。距离单位为最终图像像素，误改率均对同一张普通融合地图计数。')
    s.row(['分区','像素占比 %','减 v3s 正确率','减 v3s 误改率','减直接法正确率','减直接法误改率','全图贡献对 D'])
    for j,(key,title) in enumerate([('edge','边缘'),('within4','距离 (0, 4]'),('four_to_sixteen','距离 (4, 16]'),('beyond16','距边缘超过 16')]):
        old,base=dist['dev','snet',key],dist['dev','ddd',key]
        s.row([title,num(old,'share_pct',3),sign(old['rate_pp']),sign(old['harm_rate_pp']),sign(base['rate_pp']),
               sign(base['harm_rate_pp']),sign(base['whole_pp'],6)],j)
    audit=read(PUB/'guard_macro.csv')
    s.section('O    追加探索 · 两视角写入保护','开发后增加，不能替代主组。保护前后分别从空图运行，变化会传播到后续决策。')
    s.row(['受保护策略','开窗数','介入提案','实际介入','全图正确率 %','减直接法','减原模型','边缘变化','非边缘误改差'])
    for j,r in enumerate(audit):
        title=('开发' if r['split']=='dev' else '训练来源')+' · '+('Transformer' if r['arm']=='guarded' else 'MLP')
        s.row([title,r['windows'],r['offered'],r['accepted'],num(r,'ok10_pct',5),sign(r['change_vs_D']),
               sign(r['change_vs_model']),sign(r['edge_change']),sign(r['harm_change'])],j)
    side=table('guard_corridor','fold','arm')
    s.section('P    追加探索 · 整圈留出','使用同一 P1 和 X1；不动原始对照。逐方案额外投影不计为一次真实写图。')
    s.row(['策略','完整场 %','限点场 %','完整场减直接','限点减直接','完整场减原模型','限点减原模型'])
    for j,(arm,parent,title) in enumerate([('guarded','selective','保护 Transformer'),('guardpool','pool','保护 MLP')]):
        val=lambda b,tag='':float(side['0',tag+b]['ok10_pct'])
        s.row([title,sign(val(arm))[1:],sign(val(arm,'limit_'))[1:]]+[sign(val(arm,tag)-val(z,tag),6)
          for z in ('ddd',parent) for tag in ('','limit_')],j)
    s.section('Q    追加探索 · 两次介入至少间隔 8 次写入','距离不足 8 步时使用直接解，不减少真实编辑预算。与原主组分开解释。')
    s.row(['策略','成熟窗口','介入提案','实际介入','10 cm %','减直接法','减原模型','边缘变化','非边缘误改差'])
    for j,r in enumerate(read(PUB/'gap_macro.csv')):
        title=('开发' if r['split']=='dev' else '训练来源')+' · '+('Transformer' if r['arm']=='gap' else 'MLP')
        s.row([title,r['windows'],r['offered'],r['accepted'],num(r,'ok10_pct',5),sign(r['change_vs_D']),
               sign(r['change_vs_model']),sign(r['edge_change']),sign(r['harm_change'])],j)
    s.note('在被拒绝的窗口仍使用直接几何方案。间隔控制同时改变次数和时序，不能单独归因于重叠。')
    s.note('数据来源    TUM RGB-D  /  J. Sturm et al.  /  IROS 2012     ·     走廊三次行走为同一场地。效果不能外推到新地点或板端。')
    assert s.y+40<9400
    image=s.page.crop((0,0,2512,s.y+40))
    image.save(PUB/'comparison.png',optimize=True)
    print('sheet',image.size)
if __name__=='__main__':
    import os,time
    from pathlib import Path
    # The sheet also has post-hoc panels. All their dependencies must actually have finished.
    for name in ['extended','distance','guardheld','guardscores']:
        p=Path(os.environ['BASE'])/f'log/{name}.exit'
        while not p.is_file() or not p.stat().st_size:time.sleep(5)
        if p.read_text().strip()!='0':raise RuntimeError(name+' failed')
    make()
