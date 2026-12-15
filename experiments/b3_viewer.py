"""Create an offline HTML report without raw images, local paths or web requests."""
import argparse
import csv
import json
from pathlib import Path

BASE = Path(__file__).resolve().parents[1]/"results/b3"


def build():
    data = {}
    for table in ("quality", "resources", "contrasts"):
        with (BASE/f"{table}.csv").open(encoding="utf8", newline="") as f:
            data[table] = list(csv.DictReader(f))
    scenes = json.loads((BASE/"calibration.json").read_text(encoding="utf8"))["scenes"]
    data["errors"] = [
        [key, mode, *[1e6*(row["model_ce"][k]-row["source_constant_ce"][k])
                      for k in ("exposure", "direction", "total")]]
        for key, scene in scenes.items() for mode, row in scene["modes"].items()
    ]
    return PAGE.replace("__B3__", json.dumps(data, separators=(",", ":"),
                                             allow_nan=False).replace("<", "\\u003c"))


PAGE = """<!doctype html><html lang="zh-CN"><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<meta http-equiv="Content-Security-Policy" content="default-src 'none'; script-src 'unsafe-inline'; style-src 'unsafe-inline'">
<title>SplatGain B3 · 高斯贡献与计算开销</title>
<style>
*{box-sizing:border-box}body{background:#f5f5f0;color:#19313b;margin:0;font:15px/1.6 system-ui,"Microsoft YaHei",sans-serif;font-variant-numeric:tabular-nums}
header{background:#143447;color:#fff;border-bottom:4px solid #31ad96;padding:25px 0}header div,main{width:min(1220px,94%);margin:auto}
b{color:#89e2cd;letter-spacing:2px;font-size:13px}h1,h2,p{margin:0 0 6px}h1{font-size:clamp(24px,3vw,35px)}h2{font-size:19px}
article,section{background:white;border:1px solid #dadfdc;border-radius:9px;padding:16px 18px;min-width:0}section{margin:16px 0}
nav,#cards,.split{display:flex;gap:14px;flex-wrap:wrap}nav{margin:20px 0}article,label{flex:1;min-width:155px}label,small,.sub{color:#506571;font-size:13px}
strong{display:block;font-size:25px}select{display:block;width:100%;padding:9px;margin-top:4px;border:1px solid #b6c5cc;border-radius:6px;background:white;font:15px system-ui;color:#183944}
.scroll{overflow:auto}table{width:100%;border-collapse:collapse;font-size:14px;margin:7px 0}td,th{text-align:right;white-space:nowrap;padding:6px 9px;border-bottom:1px solid #e2e9e9}
td:first-child,th:first-child{text-align:left}th{background:#edf1f2}tr.on{background:#e4f5ee;font-weight:600}tr:hover{background:#f1f6fb}
.win{color:#006955}.loss{color:#b33918}.split section{flex:1;min-width:min(100%,500px);margin:0}footer{padding:17px 0 32px}
@media(max-width:680px){section,article{padding:10px}nav,#cards{gap:8px}article,label{min-width:135px}strong{font-size:20px}}
</style><body><header><div><b>SPLATGAIN　 /　 B3　　　2026.12.15</b>
<h1>一颗高斯能补回多少表面，又会破坏多少？</h1>
<p>主模型在 4 段中有 3 段改善，走廊退化。给 B1 相同的底层优化后，4 段的建图耗时均增加。保留 B1 作为稳定基线。</p></div></header>
<main><nav>
<label>实采片段<select id="scene"><option value="vista_b3">新检查 · 厨房</option><option value="vista_new">回归 · 走廊</option><option value="bonn">开发 · Bonn</option><option value="vista">开发 · 桌面</option></select></label>
<label>建图策略<select id="method"><option value="b3_risk">B3 主模型</option><option value="b3_raw">B3 固定尺度</option><option value="top36_fill">B2 简单补充</option></select></label>
<label>评价区域<select id="region"></select></label>
<label>正确深度容差<select id="cm"><option>10</option><option>5</option></select></label>
<label>资源比较基线<select id="cost"><option value="tiled_b1">同底座 B1</option><option value="b1">原始 B1</option></select></label>
</nav><div id="cards" aria-live="polite"></div>
<section><h2>从空地图到终态　<span id="denom" class="sub"></span></h2>
<div class="scroll"><table id="scores"></table></div>
<p id="note" class="sub"></p><small>变化相对 B1。百分点表示正确覆盖率之差。区域有重叠，请勿相加。过近、过远和漏面列为错误条数变化，负值代表该类错误减少。</small></section>
<section><h2>完整建图成本　<span class="sub">每场景独立 6 对冷进程，AB、BA 各 3 对</span></h2>
<div class="scroll"><table id="costs"></table></div><p id="verdict"></p>
<small>两种上界均不超过 1 才通过单项。列出的均值为算术均值，比值为配对比值的几何均值。固定尺度的耗时为观察质量后追加，所有成本均与选取的评价区域、容差无关。</small></section>
<div class="split"><section><h2>冻结快照和连续建图</h2><small>当前片段 · 全图 10 cm · 每行前者减后者</small><div class="scroll"><table id="pairs"></table></div>
<p class="sub">冻结列为相同 B1 旧图上的事件差值之和。连续列为两条策略从空图独立建图后的终态差值。两者可能异号。</p></section>
<section><h2>作用大小与方向分开看</h2><small>开发集交叉熵减去源场景常量基准，乘 10⁶，越低越好。</small>
<div class="scroll"><table id="errors"></table></div><p class="sub">10 组的方向项全部变差。总损失下降不能证明模型学会了区分补回和破坏。</p></section></div>
<footer class="sub">B1 参考建图器 · 给定位姿 · CPU 在线建图，留出评分独立执行。三段 VisTa3D 共享数据来源，只有厨房为 B3 新片段。输入图像不随此页分发。</footer>
</main><script>
const data=__B3__, $=s=>document.getElementById(s),val=s=>$(s).value;
const labels={b1:'原始 B1',tiled_b1:'同底座 B1',top36_fill:'B2 简单补充',route_interaction_fill:'B2 门控交互',interaction_fill:'B2 全交互',b3_raw:'固定尺度',b3_pooled:'射线等权',b3_views:'视角等权',b3_grouped:'姿态组等权',b3_risk:'B3 主模型',b3_unary:'主模型关交互'};
const regions={full:'全图',object:'目标物体',ring:'物体周边',edge:'深度边界',non_edge:'非边界'};
const fmt=(v,n=0)=>(+v).toFixed(n),sign=(v,n=0)=>(+v>0?'+':'')+fmt(v,n);
const delta=(v,n=0,dir=1)=>'<span class="'+(dir*v>0?'win':dir*v<0?'loss':'')+'">'+sign(v,n)+'</span>';
const tr=(cells,on=false)=>'<tr class="'+(on?'on':'')+'"><td>'+cells.join('</td><td>')+'</td></tr>';
const table=(id,h,rows)=>$(id).innerHTML='<tr><th>'+h.join('</th><th>')+'</th></tr>'+rows.join('');
const card=(a,b,c)=>'<article><small>'+a+'</small><strong>'+b+'</strong><small>'+c+'</small></article>';
function render(){
 const s=val('scene'),m=val('method'),old=val('region');
 const available=data.quality.filter(x=>x.scene===s&&x.tolerance_cm===val('cm'));
 const regs=[...new Set(available.map(x=>x.region))];
 $('region').replaceChildren(...regs.map(k=>new Option(regions[k],k)));
 if(regs.includes(old))$('region').value=old;
 const list=available.filter(x=>x.region===val('region')), r=list.find(x=>x.method===m), base=list.find(x=>x.method==='b1');
 $('denom').textContent=r.queries+' 个留出视角 · '+r.rays+' 条有效射线 · 容差 '+val('cm')+' cm';
 $('cards').innerHTML=card('正确覆盖率',fmt(r.correct_pct,4)+'%','原始 B1　'+fmt(base.correct_pct,4)+'%')+
 card('净正确射线',delta(r.net)+' 条',sign(r.delta_pp,4)+' 个百分点')+card('补回 / 破坏',r.recovered+' / '+r.damaged,'同一有效参考集')+card('终态高斯数',r.points,'原始 B1　'+base.points);
 table('scores',['策略','正确 %','Δ 百分点','补回','破坏','净增','Δ 过近','Δ 过远','Δ 漏面','Δ PSNR dB','Δ SSIM'],
 list.map(a=>tr([labels[a.method],fmt(a.correct_pct,4),delta(a.delta_pp,4),a.recovered,a.damaged,delta(a.net),delta(a.near_delta,0,-1),delta(a.far_delta,0,-1),delta(a.miss_delta,0,-1),sign(a.delta_psnr_db,4),sign(a.delta_ssim,5)],a.method===m)));
 $('note').textContent=({vista_b3:'厨房主模型在 10 cm 全图净增 254 条，物体区域仅净增 1 条，深度边界净减 16 条。',vista_new:'走廊主模型在 10 cm 深度边界净减 45 条，非边界净增 8 条。',bonn:'Bonn 没有相同口径的物体分割。此处的网络权重来自桌面。',vista:'桌面主模型在 10 cm 全图净增 2043 条，同时新增 1229 条过近射线。'})[s];
 const metrics={wall_s:'墙钟秒',cpu_s:'CPU 核秒',p95_ms:'帧 P95 毫秒',peak_rss_kib:'峰值 RSS KiB'};
 const c=data.resources.filter(a=>a.scene===s&&a.method===m&&a.control===val('cost'));
 table('costs',['资源','基线均值','策略均值','配对比','几何均值比上界','中位数比上界','判定'],c.map(a=>tr([metrics[a.metric],fmt(a.control_mean,4),fmt(a.method_mean,4),fmt(a.ratio,4),fmt(a.upper_mean,4),fmt(a.upper_median,4),a.passed==='True'?'通过':'未通过'])));
 $('verdict').textContent=labels[m]+' 相对 '+labels[val('cost')]+(c[0].all_passed==='True'?' 通过四项检查。该比较需考虑底层工程优化。':' 未通过四项同时不增加的要求。');
 table('pairs',['方法差','胜 / 平 / 负','冻结','连续'],data.contrasts.filter(a=>a.scene===s).map(a=>tr([labels[a.method]+' − '+labels[a.control],[a.wins,a.ties,a.losses].join(' / '),delta(a.frozen_net),delta(a.rolled_net)],a.method===m&&a.control==='b1')));
}
table('errors',['测试片段','监督','大小','方向','总计'],data.errors.map(([s,m,a,b,c])=>tr([s==='bonn'?'Bonn':'桌面',labels['b3_'+m],delta(a,3,-1),delta(b,3,-1),delta(c,3,-1)],m==='risk')));
document.querySelectorAll('select').forEach(e=>e.onchange=render);render();
</script></body></html>"""


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    out = parser.parse_args().output
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("x", encoding="utf8", newline="") as f:
        f.write(build())
