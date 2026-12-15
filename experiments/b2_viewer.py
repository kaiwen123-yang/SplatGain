"""Build a standalone report from public B2 receipts, using only the standard library."""
import argparse
import json
from pathlib import Path
from b2_report import BASE, collect


def build():
    scores, runs = collect()
    read = lambda name: json.loads((BASE/name).read_text(encoding="utf8"))
    evidence = dict(scores=scores, runs=runs,
                    influence=read("influence.json")["contrasts"],
                    finite={k: v["summary"] for k,v in read("finite_pairs.json").items()},
                    errors=read("prediction_check.json"))
    text = json.dumps(evidence, separators=(",", ":"), allow_nan=False).replace("<", "\\u003c")
    return PAGE.replace("__B2__", text)


PAGE = """<!doctype html><html lang="zh-CN"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<meta http-equiv="Content-Security-Policy" content="default-src 'none'; script-src 'unsafe-inline'; style-src 'unsafe-inline'">
<title>SplatGain B2 · 写入交互与资源验证</title>
<style>
*{box-sizing:border-box}body{background:#f3f6f5;margin:0;color:#173540;font:15px/1.65 system-ui,"Microsoft YaHei",sans-serif;font-variant-numeric:tabular-nums}
header{background:#113241;color:white;border-bottom:5px solid #40b8a1;padding:31px 0 24px}header>div,main{max-width:1270px;padding:0 34px;margin:auto}
h1,h2,h3,p{margin:0 0 9px}h1{font-size:clamp(24px,3vw,34px)}h2{font-size:21px}h3{font-size:16px}header p{max-width:1020px;color:#dfedec}.brand{letter-spacing:2px;color:#8ee6d1;font-size:13px;font-weight:bold}
main{padding-bottom:36px}.flex,.filters,.cards{display:flex;gap:12px;flex-wrap:wrap;align-items:center}.filters{margin:20px 0}.filters label{flex:1;min-width:130px}
label,small,.hint{color:#506a72;font-size:13px}select{background:white;color:#163541;border:1px solid #afc7c6;font:15px system-ui,"Microsoft YaHei";border-radius:5px;padding:9px;margin-top:4px;width:100%}section,.cards article{border:1px solid #d5dedd;background:white;padding:18px 21px;border-radius:9px;margin:16px 0;min-width:0}.cards article{margin:0;flex:1;min-width:165px}.cards strong{display:block;font-size:25px}.good{color:#00715e}.bad{color:#a23f20}.scroll{overflow:auto}table{border-collapse:collapse;width:100%;font-size:14px;margin:8px 0 13px}td,th{text-align:right;padding:7px 10px;white-space:nowrap;border-bottom:1px solid #e4ebe9}td:first-child,th:first-child{text-align:left}th{background:#e8f0ee;font-weight:650}tr.current{background:#eef4ff}tr:hover{background:#f7f9f5}.accent{background:#e7f0ff;border-radius:4px;padding:2px 7px;color:#204b8f}.note{border-left:4px solid #bb6337;padding-left:12px;margin-top:11px}.grid{display:grid;grid-template-columns:1fr 1fr;gap:18px}.grid section{margin-top:0}button{font:inherit;border:1px solid #b6ceca;border-radius:5px;background:white;cursor:pointer;color:#0b6556;padding:2px 9px}button:hover{background:#dff4f0}.spark{display:flex;align-items:center;justify-content:space-around;gap:2px;height:92px;background:linear-gradient(to bottom,#fff 49%,#c4d3d4 49%,#c4d3d4 51%,#fff 51%);margin:10px 0}.spark div{flex:1;position:relative;height:100%}.spark b{display:block;width:85%;position:absolute;border-radius:1px}.zero{background:#99a7aa}footer{font-size:13px;color:#4b656d}
@media(max-width:850px){header>div,main{padding-left:15px;padding-right:15px}.grid{grid-template-columns:1fr;gap:0}.cards article{min-width:135px;padding:10px}section{padding:12px}.cards strong{font-size:20px}td,th{padding:6px}}
</style></head><body><header><div><div class="brand">SPLATGAIN　/　B2　 ·　2026.12.15</div>
<h1>哪些高斯值得一起写入？</h1>
<p>真实双删能解释大部分已测组合误差，但跨场景网络还没稳定学会。简单深度补充在三段的 10 cm 终态覆盖都略有改善。把底层优化也给 B1 后，严格的零额外开销仍未通过。</p></div></header>
<main>
<div class="filters">
<label>实采片段<select id="scene"><option value="bonn">Bonn · 外部扫描</option><option value="vista" selected>VisTa3D · 桌面物体</option><option value="vista_new">VisTa3D · 新走廊物体</option></select></label>
<label>动作策略<select id="policy"><option value="top36_fill">前 36 + 深度补充</option><option value="route_interaction_fill">门控交互 + 深度补充</option></select></label>
<label>评估区域<select id="reg"><option value="full">全图</option><option value="object">物体</option><option value="ring">物体邻环</option><option value="edge">深度边界</option><option value="non_edge">非边界</option></select></label>
<label>正确容差<select id="cm"><option value="10">10 cm</option><option value="5">5 cm</option></select></label>
</div>
<div class="cards" id="cards"></div>
<section><h2>从空图连续建图　<span class="accent" id="scope"></span></h2>
<p class="hint" id="context"></p><div class="scroll"><table id="scores"></table></div>
<p class="hint">主指标为留出射线 10 cm 正确覆盖。每行相对同一片段的 B1 终态。净变化等于补回减破坏，未命中计不正确。Δ 表示相对 B1 的变化，pp 表示百分点。未运行的对照不填零。</p>
<p id="caution" class="note"></p></section>
<section><div class="flex"><h2>系统开销　</h2><label><select id="cost"><option value="orig">对原始 B1</option><option value="shared">对共享相同优化的 B1</option></select></label></div>
<p class="hint">同机 WSL，单线程 CPU，按相同输入做 6 对 AB/BA 测量。表中均值是绝对值的算术平均，比值为配对比的几何平均。两种单侧上界都 ≤ 1 才通过该资源项。</p>
<div class="scroll"><table id="costs"></table></div><p id="verdict"></p>
<p class="hint">计入进程启动、图像读取、模型加载、推理和地图更新。不计一次性预编译、离线标签、训练和评估，不包含相机跟踪。共享的工程优化包括光栅缓存、分块峰值和逐行解码。</p></section>
<div class="grid"><section><h2>交互项怎样影响同一旧图？</h2>
<label>比较同一权重的两种选择方式<select id="phase"></select></label>
<div id="eventSummary"></div><div class="spark" id="bars"></div>
<p id="eventNote" class="hint"></p><p class="hint">柱高为每个事件开启二阶读出后多建对的射线数。绿色为正，橙色为负。悬停可看事件编号。重复查询不是独立样本，不能加成最终地图的净改善。</p></section>
<section><h2>真实交互和预测交互有多远？</h2><div id="pairs"></div>
<p class="hint">两项都用实际删除测量时，误差反映截断与漏边。两项都由模型估计时还要承担预测误差。12 点集合未参与拟合，单位是净正确射线条数的平均绝对误差。</p></section></div>
<footer>给定位姿的实采短片段 · 160 × 120 · B1 参考高斯写入器。Bonn 用独立激光参考，VisTa3D 的物体来自扫描配准，背景为融合参考。门控和深度补充均为探索性版本。首轮策略及失败结果完整保留。</footer>
</main>
<script>
const d=__B2__, $=id=>document.getElementById(id), val=id=>$(id).value,
 fmt=(n,p=3)=>Number(n).toFixed(p), sig=(n,p=3)=>(n>0?'+':'')+fmt(n,p), tone=x=>x>0?'good':x<0?'bad':'',
 num=x=>x.toLocaleString('en-US'), delta=(x,p=0)=>'<b class="'+tone(x)+'">'+sig(x,p)+'</b>',
 table=(cols,rows)=>'<thead><tr>'+cols.map(t=>'<th>'+t+'</th>').join('')+'</tr></thead><tbody>'+rows.join('')+'</tbody>',
 tr=(r,on=false)=>'<tr class="'+(on?'current':'')+'">'+r.map(x=>'<td>'+x+'</td>').join('')+'</tr>',
 card=(t,x,y)=>'<article><small>'+t+'</small><strong>'+x+'</strong><small>'+y+'</small></article>';
const names={b1:'B1 原版',top36:'只取前 36',physical:'局部深度规则',mlp:'逐点 MLP',plain:'普通注意力',unary:'几何注意力 · 一阶',interaction:'B2 · 交互',top36_fill:'前 36 + 深度补充',physical_fill:'局部规则 + 补充',unary_fill:'一阶 + 补充',interaction_fill:'交互 + 补充',route_unary_fill:'门控一阶 + 补充',route_interaction_fill:'门控交互 + 补充'};
const phases={primary:'首轮 · 保留 36',refill:'始终补充',routed:'门控补充',extra:'新房间 · 门控补充'};
function render(){
 const s=val('scene'), k=val('policy');
 for(const o of $('reg').options)o.disabled=s==='bonn'&&['object','ring'].includes(o.value);
 if($('reg').selectedOptions[0].disabled)$('reg').value='full';
 const rows=d.scores.filter(r=>r.scene===s&&r.cm===+val('cm')&&r.region===val('reg')&&names[r.variant]);
 const r=rows.find(a=>a.variant===k);
 $('scope').textContent=num(r.rays)+' 条有效参考射线';
 $('context').textContent=({bonn:'24 帧建图 · 8 帧留出 · 门控交互没有调用网络',vista:'36 帧建图 · 12 帧留出 · 门控交互调用网络 32 次',vista_new:'18 帧建图 · 6 帧留出 · 新物体检查，门控交互调用网络 15 次'})[s];
 $('cards').innerHTML=card('正确覆盖',fmt(r.coverage_percent)+'%','B1 '+fmt(rows[0].coverage_percent)+'%')+card('净变化',delta(r.delta_pp,4)+' pp','净正确 '+sig(r.net,0)+' 条')+card('补回 / 破坏',num(r.recovered)+' / '+num(r.damaged),'未命中变化 '+sig(r.miss_delta,0))+card('终态高斯',num(r.points),'B1 '+num(rows[0].points));
 $('scores').innerHTML=table(['策略','正确覆盖 %','Δ pp','补回','破坏','净增','Δ 未命中','Δ PSNR dB','Δ SSIM'],rows.map(a=>tr([names[a.variant],fmt(a.coverage_percent,4),delta(a.delta_pp,4),num(a.recovered),num(a.damaged),delta(a.net),sig(a.miss_delta,0),sig(a.delta_db,4),sig(a.delta_ssim,5)],a.variant===k)));
 const far=Math.round(r.far_delta_pp*r.rays/100),near=-far-r.net-r.miss_delta;
 $('caution').textContent='过近变化 '+sig(near,0)+' 条，过远变化 '+sig(far,0)+' 条，未命中变化 '+sig(r.miss_delta,0)+' 条。几何净增可以同时伴随新的错误前景。';
 const key=val('cost')==='shared'?(k==='top36_fill'?'rule_shared':'route_shared'):(k==='top36_fill'?'cost_rule_stream':'cost_route');
 const cs=d.runs.filter(a=>a.audit===key&&a.scene===s),legend={wall_s:'总墙钟 s',cpu_s:'CPU 核秒',p95_ms:'帧时延 P95 ms',peak_rss_kib:'峰值 RSS KiB'};
 $('costs').innerHTML=table(['资源','基线均值','策略均值','比值','均值比上界','中位比上界','判定'],cs.map(a=>tr([legend[a.metric],fmt(a.baseline_mean),fmt(a.variant_mean),fmt(a.ratio,4),fmt(a.mean_upper,4),fmt(a.median_upper,4),a.passed?'通过':'未通过'])));
 $('verdict').textContent=cs[0].all_four?'四项都通过。质量仍须按上表另外判断。':'这一对照未能证明四项开销同时不增加。';
 const prior=val('phase'),opts=Object.keys(phases).filter(p=>d.influence[p][s]);
 $('phase').replaceChildren(...opts.map(p=>new Option(phases[p],p)));
 if(opts.includes(prior))$('phase').value=prior;
 plot();
 const err=d.errors[s];
 if(!err){$('pairs').textContent='新片段只按预先确定的策略检查，未在该片段测量训练用的双删标签。';return}
 const f=d.finite[s];$('pairs').innerHTML='<p>近邻非零 '+f.second.nonzero+' / '+f.second.count+'，远对照非零 '+f.far_second.nonzero+' / '+f.far_second.count+'。</p><div class="scroll"><table>'+table(['信息来源','随机删除','集中删除'],[['oracle_unary','实测一阶'],['oracle_pair','实测一阶 + 实测二阶'],['learned_unary','预测一阶'],['learned_pair','预测一阶 + 预测二阶']].map(([a,b])=>tr([b,fmt(err.random_12.mae[a]),fmt(err.cluster_12.mae[a])])))+'</table></div>';
}
function plot(){
 const x=d.influence[val('phase')][val('scene')],r=x.frozen_summary,scale=Math.max(1,...x.frozen_events.map(e=>Math.abs(e.delta)));
 $('eventSummary').innerHTML='<p>胜 / 平 / 负　<b>'+r.win+' / '+r.tie+' / '+r.loss+'</b>　净差 '+delta(r.total)+'</p>';
 $('bars').innerHTML=x.frozen_events.map(e=>'<div title="事件 '+e.event+'　'+sig(e.delta,0)+' 条"><b style="'+(e.delta>0?'bottom':'top')+':50%;height:'+Math.max(.8,45*Math.abs(e.delta)/scale)+'%;background:'+(e.delta>0?'#008677':e.delta<0?'#bd5332':'#99a7aa')+'"></b></div>').join('');
 $('eventNote').textContent='改变选择 '+r.changed+' / '+r.n+' 次。'+(r.max_positive_event==null?'没有正收益事件。':'去掉最大正贡献事件 #'+r.max_positive_event+'，净差变为 '+sig(r.without_max_positive,0)+' 条。');
}
for(const id of ['scene','reg','cm','cost','policy'])$(id).onchange=render;
$('phase').onchange=plot;render();
</script></body></html>"""


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output", required=True, type=Path)
    a = p.parse_args()
    a.output.parent.mkdir(parents=True, exist_ok=True)
    with a.output.open("x", encoding="utf8") as stream:
        stream.write(build())
