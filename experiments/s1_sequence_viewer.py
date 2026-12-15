"""Build a local-only RGB playback with the S1 timing audit. Never publish the HTML."""
import argparse
import base64
from io import BytesIO
import json
from pathlib import Path
import sys

from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "src")]
from experiments.s1_video_audit import CLIPS
from splatgain.real.sequence import Sequence
from splatgain.real.verify import load


def build(work):
    data = load(ROOT / "results/s1/video_audit.json")["clips"]
    scales = load(ROOT / "results/s1/scale_replay.json")["clips"]
    for name, folder in CLIPS.items():
        scene = data[name]
        if name != "bonn":
            scale = scene["scale"] = scales[name]
            if (scale["manifest"] != scene["sequence_sha256"]
                    or scale["queries"] != [q["query"] for q in scene["queries"]]):
                raise ValueError("Scale experiment on different inputs")
        seq = Sequence(work / folder / "sequence.json", stride=4)
        archive = load(seq.root / "tx02/manifest.json")
        report = (ROOT / f"results/real_v1/{name}_report.json.gz"
                  if name in ("bonn", "vista") else seq.root / "report02.json")
        hashes = load(report)["query_hashes"]
        hashes.update({r["frame_id"]: r["input_hash"] for r in archive["events"]})
        if seq.sha != scene["sequence_sha256"] or seq.sha != archive["sequence_sha256"]:
            raise ValueError("Unexpected sequence")
        frames = scene["frames"] = []
        start = seq.info["frames"][0]["timestamp"]
        for i, rec in enumerate(seq.info["frames"]):
            query = rec["role"] == "query"
            frame = seq._read(rec, query)
            if query != (i % 4 == 3) or frame.fingerprint != hashes[frame.uid]:
                raise ValueError("Unexpected frame or role")
            t = round(frame.time - start, 6)
            score = scene["queries"][i // 4]
            if query and (frame.uid != score["query"] or t != score["seconds"]
                          or frames[-1]["id"] != score["previous_frame"]):
                raise ValueError("Frame/score misalignment")
            # Use only RGB. Discard file metadata and never export depth or reference masks.
            jpg = BytesIO()
            with Image.open(seq.file(rec["rgb"])) as img:
                img = img.convert("RGB")
                img.thumbnail((480, 360), Image.Resampling.LANCZOS)
                img.info.clear()
                img.save(jpg, format="JPEG", quality=84)
            frames.append(dict(id=frame.uid, t=t, query=query,
                               rgb=base64.b64encode(jpg.getvalue()).decode("ascii")))
        if len(frames) != 4 * len(scene["queries"]):
            raise ValueError("Incomplete clip")
    payload = json.dumps(data, separators=(",", ":"), allow_nan=False).replace("<", "\\u003c")
    return PAGE.replace("__DATA__", payload)


PAGE = """<!doctype html><html lang="zh-CN"><head>
<meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<meta http-equiv="Content-Security-Policy" content="default-src 'none'; img-src data:; style-src 'unsafe-inline'; script-src 'unsafe-inline'; base-uri 'none'; form-action 'none'">
<title>SplatGain · 实采序列回放</title>
<style>
*{box-sizing:border-box}body{background:#f3f5f5;color:#182f38;margin:0;font:15px/1.5 system-ui,"Microsoft YaHei",sans-serif;font-variant-numeric:tabular-nums}
header{background:#0c323d;color:#fff;border-bottom:4px solid #16ad92;padding:19px 0}
main,header>div{width:min(1160px,94%);margin:auto}h1,h2,p{margin:0}h1{font-size:clamp(21px,3.7vw,31px)}
h2{font-size:19px}header small{color:#9ce1d8;letter-spacing:1.5px;font-weight:650}
.row,nav{display:flex;align-items:center;flex-wrap:wrap;gap:8px}.between{justify-content:space-between}
button,select{color:inherit;background:white;border:1px solid #b8c9cd;border-radius:7px;padding:6px 10px;font:inherit;cursor:pointer}
button:hover{background:#e7f6f4}button:disabled{opacity:.45;cursor:default}
button[aria-pressed=true],#play{background:#086f67;color:#fff;border-color:#086f67}
nav{padding:15px 0}.jump button{color:#074d49;border-color:#9bc8be;background:#e4f3ef;font-size:14px}
article{display:grid;grid-template-columns:minmax(0,1fr) minmax(0,1.16fr);gap:15px}
section{padding:17px;background:white;border:1px solid #d2dee0;border-radius:12px;min-width:0}
.note,small,footer{font-size:13px;color:#506a73}.role{padding:2px 9px;border-radius:5px;background:#e9eff3;font-weight:600}
.query{background:#d3f1e7;color:#005b50}img{display:block;width:100%;aspect-ratio:4/3;border-radius:7px;margin:11px 0;object-fit:cover}
input{width:100%;margin:8px 0 12px;accent-color:#087e6b;cursor:pointer}
#ticks{display:flex;gap:3px;margin-top:7px}#ticks button{flex:1;font-size:13px;min-width:0;padding:5px 0}
.hint{background:#f0f5f6;border-radius:6px;padding:9px 12px;margin:12px 0;color:#354f5b;font-size:14px}
.cards{display:grid;grid-template-columns:repeat(3,1fr);gap:6px;margin:12px 0}.card{border:1px solid #d6e0e3;border-radius:8px;padding:9px 6px;text-align:center}
.card b{display:block;font-size:clamp(21px,3vw,31px);line-height:1.3}.pos{color:#00705a}.neg{color:#b13817}
table{border-collapse:collapse;width:100%;font-size:14px;margin:10px 0}
td,th{text-align:right;border-bottom:1px solid #e2e9ea;padding:7px 4px}
th{font-size:13px;color:#486571;font-weight:500;background:#f4f7f8}td:first-child,th:first-child{text-align:left}
.focus{background:#ebf8f4;font-weight:650}.sub{margin-top:16px}#fork{margin:15px 0}
#scale{margin-bottom:15px;border-top:3px solid #186b6d}#scale .row{gap:6px}
#scale .note{margin-top:5px}#scale td:nth-child(3),#scale td:nth-child(5){font-weight:650}
footer{padding-bottom:18px}.forktable{overflow:auto}.forktable table{min-width:570px}
@media(max-width:900px){article{grid-template-columns:1fr}img{max-width:480px;margin:10px auto}section{padding:12px}button,select{font-size:14px;padding:5px 7px}}
@media(max-width:450px){table,th,#ticks button,.card,.card small{font-size:12px}.row,nav{gap:5px}.card{padding:6px 1px}td,th{padding:6px 2px}#ticks{display:grid;grid-template-columns:repeat(6,1fr)}}
</style></head>
<body><header><div><small>SPLATGAIN　/　实采 RGB-D　·　仅供本地查看</small>
<h1>同一个视角，地图越写越准吗？</h1></div></header>
<main><nav class="between"><div id="scenes" class="row"></div>
<div class="row jump"><button id="desk">桌面 0040 · 单次改写</button><button id="hall">走廊 0004 · 先好后坏</button></div>
<div class="row"><select id="method" aria-label="连续建图策略"><option value="b3_risk">B3 主模型</option><option value="route_interaction_fill">B2 门控</option><option value="top36_fill">简单补充</option></select>
<select id="cm" aria-label="正确深度容差"><option value="10">10 cm</option><option value="5">5 cm</option></select></div></nav>
<section id="scale">
<div class="row between"><h2 id="scaleTitle"></h2>
<div class="row"><select id="extent" aria-label="统计范围"><option value="all">整段汇总</option><option value="query">当前对应查询</option></select>
<select id="region" aria-label="几何区域"><option value="full">全图</option><option value="object">物体</option><option value="edge">深度边界</option></select></div></div>
<p class="note">两套地图均从空图开始。只改相机相对首帧的平移，深度和旋转保持原值。0.256 是待核实的尺度假设。表内为深度正确率，括号内为相对同尺度 B1 的净正确射线数。</p>
<div class="forktable"><table><thead><tr><th>连续建图</th><th>查询前 · 原值</th><th>查询前 · ×0.256</th><th>终态 · 原值</th><th>终态 · ×0.256</th></tr></thead><tbody id="scaleRows"></tbody></table></div>
<p id="gate" class="note"></p></section>
<article><section>
<div class="row between"><h2 id="frameTitle"></h2><span id="role" class="role"></span></div>
<img id="rgb" alt="实采 RGB 画面">
<div class="row between"><strong id="time"></strong><small id="count"></small></div>
<input aria-label="按采集顺序切换帧" type="range" id="seek" min="0" step="1">
<div class="row between"><div class="row"><button id="start">从头看</button><button id="back">上一帧</button><button id="play">播放</button><button id="forward">下一帧</button></div>
<select id="rate" aria-label="播放倍速"><option value=".25">0.25 倍</option><option value=".5">0.5 倍</option><option value="1" selected>原速</option></select></div>
<div class="sub note">跳到留出查询帧</div><div id="ticks"></div>
</section><section>
<div class="row between"><h2 id="queryTitle"></h2><strong id="chosen"></strong></div>
<p id="hint" class="hint"></p><strong>原始尺度 · 连续建图相对同期 B1 的净正确射线</strong>
<div id="cards" class="cards"></div>
<table><thead><tr><th>评分时刻</th><th>补回</th><th>破坏</th><th>过近变化</th><th>边界净增</th><th>物体净增</th></tr></thead><tbody id="details"></tbody></table>
<p class="note" id="base"></p>
<h2 class="sub">换一种策略</h2><table><thead><tr><th>净正确射线</th><th>查询前</th><th>再写三帧</th><th>终态</th></tr></thead><tbody id="all"></tbody></table>
<p class="note">此处三列只按原始尺度评分，查询帧不写入地图。过近变化为正表示过近预测变多。横线表示没有后续帧或缺少物体标注。</p>
</section></article>
<section id="fork"><h2 id="forkTitle"></h2><p id="forkIntro" class="hint"></p>
<div class="forktable"><table><thead><tr><th>相对 B1 净增</th><th>查询前</th><th>固定三次动作</th><th>重算三次动作</th><th id="nextq"></th><th>重算至终态</th></tr></thead><tbody id="forkRows"></tbody></table></div>
<p class="note">只改查询前的一次选点。固定动作沿用 B1 原添加记录，重算动作由同一 B1 策略根据各自的地图重新选择。仅“下一查询”更换评分视角。该分叉未测 B2 门控。</p></section>
<footer>本地嵌入 128 张 RGB 缩略图，按相对采集时间播放。图像来自 Bonn 和 VisTa3D 的四段已看过的开发片段。深度在给定位姿、160 × 120 下评估。原图只说明场景，不能直接显示地图误差。请勿上传本文件。</footer></main>
<script>
const data=__DATA__, $=id=>document.getElementById(id);
const scenes={bonn:'Bonn 推车',vista:'桌面',vista_new:'走廊',vista_b3:'厨房'};
const methods={top36_fill:'简单补充',route_interaction_fill:'B2 门控',b3_risk:'B3 主模型'};
const steps=['prefix','plus3','final'],labels=['查询前','再写三帧','终态'];
const sign=n=>n==null?'—':n>0?'+'+n:String(n), tone=n=>n>0?'pos':n<0?'neg':'';
const cell=n=>'<td class="'+tone(n)+'">'+sign(n)+'</td>';
let scene,clip,i,timer=null;
function scaleTable(index,m,cm){
 const s=clip.scale;$('scale').hidden=!s;
 if(!s)return;
 const single=$('extent').value==='query',region=$('region').value;
 $('scaleTitle').textContent=scenes[scene]+' · 平移尺度复核 · '+(single?'查询 '+s.queries[index]:'全部 '+s.queries.length+' 次查询')+' · '+cm+' cm';
 const cells=[['prefix','original'],['prefix','scale0256'],['final','original'],['final','scale0256']];
 $('scaleRows').innerHTML=Object.entries({b1:'B1',...methods}).map(([k,title])=>{
  const cols=cells.map(([when,mode])=>{
   const r=s[mode][when][cm][region], v=(single?r.per_query[index]:r.methods)[k];
   const n=v.states.reduce((a,b)=>a+b);
   return '<td>'+(n?(100*v.states[1]/n).toFixed(2)+'%'+(k==='b1'?'':' ('+sign(v.net)+')'):'—')+'</td>';
  });
  return '<tr class="'+(k===m?'focus':'')+'"><td>'+title+'</td>'+cols.join('')+'</tr>';
 }).join('');
 $('gate').textContent='整段 B2 门控调用网络 '+s.original.diagnostics.model_calls.route_interaction_fill+' 次，缩放后 '+s.scale0256.diagnostics.model_calls.route_interaction_fill+' 次。下方三帧比较与单次改写均只测了原尺度。';
}
function draw(){
 const f=clip.frames[i], index=Math.floor(i/4), q=clip.queries[index], m=$('method').value, cm=$('cm').value;
 scaleTable(index,m,cm);
 $('frameTitle').textContent=scenes[scene]+' · '+f.id;
 $('role').textContent=f.query?'留出查询':'建图帧';$('role').className='role'+(f.query?' query':'');
 $('rgb').src='data:image/jpeg;base64,'+f.rgb;$('rgb').alt=scenes[scene]+' '+f.id;
 $('time').textContent=f.t.toFixed(3)+' / '+clip.frames.at(-1).t.toFixed(3)+' s';
 $('count').textContent='第 '+(i+1)+' / '+clip.frames.length+' 帧';
 $('seek').value=i;$('back').disabled=i===0;$('forward').disabled=i===clip.frames.length-1;
 for(const b of $('ticks').children)b.setAttribute('aria-pressed',String(f.query&&b.textContent===q.query));
 $('queryTitle').textContent=(f.query?'当前查询 ':'下一查询 ')+q.query;
 $('chosen').textContent=methods[m]+' · '+cm+' cm';
 $('hint').textContent=f.query?'已写入 '+q.map_frames+' 帧。'+(q[cm].plus3?'比较同一视角在三个时刻的深度。':'已到片尾，查询前地图与终态相同。'):
 '当前画面仅用于建图。下方预览 '+q.seconds.toFixed(3)+' s 的留出查询 '+q.query+'，分数不属于当前帧。';
 const v=q[cm], bars=steps.map(k=>v[k]?.[m]);
 $('cards').innerHTML=bars.map((b,j)=>'<div class="card"><small>'+labels[j]+'</small><b class="'+tone(b?.net)+'">'+sign(b?.net)+'</b></div>').join('');
 $('details').innerHTML=bars.map((b,j)=>'<tr><td>'+labels[j]+'</td>'+(b?'<td>'+b.gain+'</td><td>'+b.harm+'</td><td>'+sign(b.states[0]-v[steps[j]].b1.states[0])+'</td><td>'+sign(b.edge_net)+'</td><td>'+sign(b.object_net)+'</td>':'<td colspan="5">没有后续三帧</td>')+'</tr>').join('');
 const base=v.prefix.b1.states;
 $('base').textContent='查询前 B1 有 '+base[1]+' / '+base.reduce((a,b)=>a+b)+' 条正确，'+methods[m]+' 有 '+bars[0].states[1]+' 条。';
 $('all').innerHTML=Object.keys(methods).map(k=>'<tr class="'+(k===m?'focus':'')+'"><td>'+methods[k]+'</td>'+steps.map(h=>cell(v[h]?.[k].net)).join('')+'</tr>').join('');
 const one=q.fork_once, next=clip.queries[index+1];
 $('forkTitle').textContent='原始尺度 · 只改一次 · 建图帧 '+q.previous_frame+' → 查询 '+q.query;
 $('forkIntro').textContent='同一张旧图和候选池。B1 原取 '+one.original+' 个点，简单补充和 B3 各取 '+one.selected+' 个。'+(next?'比较沿用旧动作与重选动作。':'本段到此结束，只能评价第一次查询。');
 $('nextq').textContent='下一查询'+(next?' '+next.query:'');
 $('forkRows').innerHTML=['top36_fill','b3_risk'].map(k=>'<tr><td>'+methods[k]+'</td>'+['prefix','plus3_fixed','plus3','next_query','final'].map(h=>cell(one[h]?.[cm][k].net)).join('')+'</tr>').join('');
}
function pause(){clearTimeout(timer);timer=null;$('play').textContent='播放'}
function seek(n){pause();i=Math.max(0,Math.min(clip.frames.length-1,n));draw()}
function pick(k,n=0){
 scene=k;clip=data[k];$('seek').max=clip.frames.length-1;
 for(const b of $('scenes').children)b.setAttribute('aria-pressed',String(b.dataset.name===k));
 $('ticks').replaceChildren();
 clip.queries.forEach((q,j)=>{const b=document.createElement('button');b.textContent=q.query;b.onclick=()=>seek(4*j+3);$('ticks').append(b)});
 seek(n);
}
function play(){
 if(timer!==null)return pause();
 if(i===clip.frames.length-1)seek(0);
 const start=performance.now(),origin=clip.frames[i].t,rate=Number($('rate').value);
 function tick(){
  if(i===clip.frames.length-1)return pause();
  const dt=(clip.frames[i+1].t-origin)*1000/rate-(performance.now()-start);
  timer=setTimeout(()=>{i++;draw();tick()},Math.max(0,dt));
 }
 $('play').textContent='暂停';tick();
}
for(const [k,title] of Object.entries(scenes)){
 const b=document.createElement('button');b.textContent=title;b.dataset.name=k;b.onclick=()=>pick(k);$('scenes').append(b);
}
function example(k,n){$('method').value='b3_risk';$('cm').value='10';pick(k,n)}
$('desk').onclick=()=>example('vista',39);$('hall').onclick=()=>example('vista_new',3);
$('seek').oninput=()=>seek(Number($('seek').value));$('play').onclick=play;
$('start').onclick=()=>{seek(0);play()};
$('back').onclick=()=>seek(i-1);$('forward').onclick=()=>seek(i+1);
$('rate').onchange=()=>{if(timer!==null){pause();play()}};
for(const k of ['method','cm','extent','region'])$(k).onchange=draw;
example('vista',39);
</script></body></html>"""


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--work", type=Path, default=ROOT / "work")
    parser.add_argument("--output", type=Path, default=ROOT / "work/s1/sequence_local.html")
    args = parser.parse_args()
    if not args.output.resolve().is_relative_to((ROOT / "work").resolve()):
        parser.error("Local imagery must stay in the ignored work directory")
    if args.output.exists():
        parser.error("Choose a fresh local file")
    html = build(args.work)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x", encoding="utf8", newline="") as out:
        out.write(html)
