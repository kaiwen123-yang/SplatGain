"""Offline explanatory page generated from public S1 statistics."""
import argparse
import json
from pathlib import Path

BASE = Path(__file__).resolve().parents[1]/"results/s1"


def build():
    def read(stem):
        return json.loads((BASE/(stem+".json")).read_text(encoding="utf8"))
    data = {}
    for split in ("section", "factors"):
        data[split] = {k:dict(all=r["all"], **r["groups"])
                       for k,r in read(split)["rows"].items()}
    data["real"] = read("real")["scenes"]
    return PAGE.replace("__DATA__", json.dumps(data, separators=(",",":"), allow_nan=False))


PAGE = """<!doctype html><html lang="zh-CN"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<meta http-equiv="Content-Security-Policy" content="default-src 'none'; style-src 'unsafe-inline'; script-src 'unsafe-inline'">
<title>SplatGain · 从一条射线理解地图更新</title>
<style>
*{box-sizing:border-box}body{margin:0;background:#f3f5f3;color:#193743;font:16px/1.65 system-ui,"Microsoft YaHei",sans-serif;font-variant-numeric:tabular-nums}
header{background:#113541;color:#fff;padding:22px 0 17px;border-bottom:4px solid #1ba996}
main,header div{width:min(1060px,94%);margin:auto}b{color:#94e5cc;font-size:13px;letter-spacing:2px}
h1,h2,p{margin:0 0 7px}h1{font-size:clamp(23px,3.4vw,33px)}h2{font-size:20px}
section{background:white;border:1px solid #d8e0e0;border-radius:10px;padding:20px 24px;margin:16px 0}
small,footer,.note{font-size:14px;color:#536d76}.note{margin-top:9px}footer{padding:0 0 24px}
.flex,.strip{display:flex;flex-wrap:wrap;gap:14px;align-items:center}.flex>div{flex:1;min-width:min(285px,100%)}
.chip{flex:1;text-align:center;font-size:14px}.sample{height:72px;border-radius:6px;margin-bottom:5px;border:1px solid #b5baba}
select,input{font:inherit;color:inherit;accent-color:#008b79;vertical-align:middle}
input{width:64%;margin:12px 4px}select{border-radius:6px;border:1px solid #b5caca;background:white;padding:4px}
aside{background:#edf7f4;border-left:4px solid #109078;padding:10px 12px;margin-top:13px}strong{color:#006e62}
.row{display:grid;grid-template-columns:190px 1fr 78px 100px;align-items:center;gap:8px;font-size:14px;margin:9px 0}.row div:nth-child(n+3){text-align:right}
.track{background:#f0f4f5;height:13px;border-radius:2px}.bar{height:100%;background:#6d8fa6;border-radius:2px}.best{background:#099780}
@media(max-width:660px){section{padding:13px}.row{grid-template-columns:105px 1fr 56px 57px;font-size:12px;gap:5px}.strip{gap:6px}}
</style></head><body><header><div><b>SPLATGAIN　/　结构实验 01</b>
<h1>一颗高斯该更透明，还是更不透明？</h1>
<p>前景的颜色和权重完全相同，换一下背景，修正方向就可能相反。</p></div></header>
<main><section><h2>01　试着换一次背景</h2>
<div class="flex"><div>
<p>假设前景灰度为 0.50。目标是让合成画面再亮一点。</p>
<label>后方表面　<select id="bg"><option value="0.9">亮墙 0.90</option><option value="0.1">暗墙 0.10</option><option value="0.5">同色 0.50</option></select></label><br>
<label>不透明度 <input type="range" min="0" max="100" value="60" id="alpha"><output id="av"></output></label>
</div><div class="strip" id="swatches"></div></div>
<aside id="tip" aria-live="polite"></aside><p class="note">单条射线的灰度示意，色块只帮助直观比较。前景越不透明，越挡住背景。前向计算用两者的加权平均，调整方向由前后颜色差决定。</p></section>
<section><h2>02　实采地图上核对方向</h2><div id="actual"></div>
<small>两张 B1 冻结地图，各抽取 1,200 条射线。对照是误将颜色分配权重用于不透明度的做法。这里检查光栅导数，不衡量地图质量。</small></section>
<section><h2>03　哪种结构修得更准？</h2>
<div class="flex"><label>合成实验　<select id="split"><option value="factors">第二轮 · 参数间传递</option><option value="section">第一轮 · 联合求解</option></select></label>
<label>扰动　<select id="group"><option value="all">全部</option><option value="old">仅旧点</option><option value="missing">旧点和缺面</option><option value="pose">旧点和相机</option><option value="pose_missing">旧点、相机和缺面</option></select></label>
<label>初始化　<select id="seed"><option value="0">两次均值</option><option>11</option><option>29</option></select></label></div>
<div id="bars"></div><p class="note">条越短，换视角后的灰度与深度矩误差越低。右侧另列选对整组动作的比例。两轮数据不同，请在同一轮中比较。固定规则没有随机初始化。</p>
<aside>两轮的全体均值中，局部修正最适合保留逐射线小网络与联合求解。跨帧检索和大模型仍待验证。</aside></section>
<footer>研究规划 v2　·　合成剖面验证与实采算子核验　·　未进行整套系统和 NX 测速</footer></main>
<script>
const data=__DATA__,$=s=>document.getElementById(s), v=s=>$(s).value;
function ray(){
 const a=Number(v('alpha'))/100,b=Number(v('bg')),y=.5*a+(1-a)*b,d=.5-b;
 $('av').textContent=Math.round(a*100)+'%';
 $('swatches').innerHTML=[['前景',.5],['背景',b],['合成',y]].map(([k,x])=>'<div class="chip"><div class="sample" style="background:hsl(0 0% '+x*100+'%)"></div>'+k+' '+x.toFixed(2)+'</div>').join('');
 const answer=d===0?'只改不透明度无法变亮':d>0?(a===1?'已到上限，不能再增大':'增大不透明度'):(a===0?'已到下限，不能再减小':'减小不透明度');
 $('tip').innerHTML='<strong>'+answer+'</strong>　每增加 1 个百分点，不考虑边界，灰度变化为 '+(d>0?'+':'')+(d*.01).toFixed(3)+'。';
}
const names={fixed:'固定联合求解',preselect:'先选点再调整',robust:'固定鲁棒求解',joint:'普通注意力 + 求解',mlp_solve:'逐射线 MLP + 求解',direct:'Transformer 直接预测',no_state:'不传物理残差',no_pair:'关闭交互',signed:'共享参数 · 带符号',absolute:'共享参数 · 绝对值',shuffled:'共享参数 · 错配'};
function bars(){
 const pool=data[v('split')],s=v('seed'),g=v('group'),runs=[];
 for(const [key,name] of Object.entries(names)){
  const vals=Object.entries(pool).filter(([id])=>id===key||(s==='0'?[key+'_11',key+'_29'].includes(id):id===key+'_'+s)).map(([,r])=>r[g]);
  if(!vals.length)continue;
  const mean=f=>vals.reduce((x,r)=>x+f(r),0)/vals.length;
  runs.push([name,mean(r=>r.mse)*1e6,mean(r=>100*r.exact/r.n)]);
 }
 runs.sort((a,b)=>a[1]-b[1]);
 $('bars').innerHTML='<div class="row note"><div>方法</div><div>误差 × 10⁶</div><div>数值</div><div>选对率</div></div>'+runs.map(([n,x,p],i)=>'<div class="row"><div>'+n+'</div><div class="track"><div class="bar '+(i?'':'best')+'" style="width:'+100*x/runs[runs.length-1][1]+'%"></div></div><div>'+x.toFixed(2)+'</div><div>'+p.toFixed(1)+'%</div></div>').join('');
}
$('actual').innerHTML=Object.entries(data.real).map(([k,r])=>'<p>'+(k==='bonn'?'Bonn':'桌面')+'　共 '+r.sign_support+' 个有效梯度。考虑遮挡后 <strong>'+r.signed_suffix.wrong_sign+' 个方向错误</strong>，误用颜色权重时有 '+r.value_allocation_proxy.wrong_sign+' 个方向错误。</p>').join('');
$('alpha').oninput=ray;$('bg').onchange=ray;
for(const id of ['split','group','seed'])$(id).onchange=bars;
ray();bars();
</script></body></html>"""


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output", type=Path, required=True)
    target = p.parse_args().output
    target.parent.mkdir(parents=True, exist_ok=True)
    with target.open("x", encoding="utf8", newline="") as f:
        f.write(build())
