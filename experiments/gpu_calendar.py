"""Render a local, unscheduled GPU budget calculator from the single IROS plan."""
import argparse
from datetime import datetime,timedelta
from html import escape
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def parse(text):
    body = text.split("### IROS 日程与算力准备",1)[1].split("### 下一批",1)[0]
    rows = [[c.strip() for c in line.strip("|").split("|")]
            for line in body.splitlines() if line.startswith("| ") and "---" not in line]
    daily = [r for r in rows if len(r)==4 and r[0].startswith("2026-")]
    windows = [r for r in rows if len(r)==6 and r[0].startswith("P")]
    weeks = [r for r in rows if len(r)==3 and " 至 " in r[0]]
    if not daily or not windows or not weeks:
        raise ValueError("missing calendar tables")
    for i,row in enumerate(daily):
        d = datetime.fromisoformat(row[0][:10])
        if row[0][-1]!="一二三四五六日"[d.weekday()] or (i and d-prev!=timedelta(days=1)):
            raise ValueError("weekday or continuity error")
        prev = d
    last = None
    for i,(key,start,end,card,hours,purpose) in enumerate(windows):
        a,b = datetime.fromisoformat(start),datetime.fromisoformat(end)
        low,high = map(int,hours.split("–"))
        if key!="P"+str(i) or not 0<low<=high or b-a!=timedelta(hours=high) or (last and a<last):
            raise ValueError("inconsistent GPU windows")
        last=b
    for times,_,_ in weeks:
        year = (prev+timedelta(days=1)).year
        a,b = (datetime.fromisoformat(f"{year}-{v}") for v in times.split(" 至 "))
        if prev+timedelta(days=1)!=a or b<a:
            raise ValueError("milestone discontinuity")
        prev=b
    return daily,windows,weeks


def table(headers,rows):
    return ('<div class="scroll"><table><thead><tr>'+
            "".join("<th>"+escape(v)+"</th>" for v in headers)+"</tr></thead><tbody>"+
            "".join("<tr>"+"".join("<td>"+v+"</td>" for v in row)+"</tr>" for row in rows)+
            "</tbody></table></div>")


def build():
    daily,windows,weeks = parse((ROOT/"docs/IROS_SYSTEM.md").read_text(encoding="utf8"))
    calendar = []
    for i,row in enumerate(windows):
        k,a,b,gpu,hours,goal = map(escape,row)
        lo,hi = hours.split("–")
        box = (f'<label><input type="checkbox" class="use" data-lo="{lo}" data-hi="{hi}" '
               f'{"checked" if i==0 else ""}> {k}</label>')
        price = (f'<input type="number" class="price" aria-label="{k} 单卡小时价格" '
                 'placeholder="单价" min="0" step="0.01">')
        calendar.append([box,a+"<br>至 "+b,gpu,goal,hours,price,'<span class="item">—</span>'])
    def plain(headers,rows):
        return table(headers,[[escape(c) for c in row] for row in rows])
    return (PAGE.replace("@WINDOWS@",table(["计入","北京时间","候选单卡","任务","卡时","元／卡时","费用区间"],calendar))
            .replace("@DAYS@",plain(["日期","主任务","并行工作","当日产物"], daily))
            .replace("@WEEKS@",plain(["2027 年","里程碑","设备"],weeks)))


PAGE = """<!doctype html>
<html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>SplatGain · 训练日程与用卡试算</title>
<style>
*{box-sizing:border-box}body{margin:0;background:#f4f6f5;color:#163338;font:15px/1.65 "Microsoft YaHei",sans-serif}
header{background:#10343b;color:white;padding:36px 5%}main,header>div{max-width:1160px;margin:auto}
main{padding:12px 16px 40px}h1{margin:8px 0;font-size:clamp(25px,4vw,36px)}h2{margin:26px 0 12px;font-size:21px}
small{color:#94dfcf;font-weight:bold;letter-spacing:1px}header p{color:#d4eae8;margin:6px 0}
.row,.stats{display:flex;flex-wrap:wrap;gap:12px;align-items:center}.stats div{background:#fff;border:1px solid #d8e5e3;
flex:1;min-width:210px;padding:15px 18px;border-radius:10px}.stats b{display:block;color:#076756;font-size:24px}
.scroll,.box{overflow:auto;border-radius:9px;background:white;border:1px solid #d8e5e3;margin-top:12px}
.box{padding:16px}table{width:100%;border-collapse:collapse;min-width:835px}td,th{padding:10px 13px;text-align:left;vertical-align:top}
th{background:#e1eeeb;font-size:13px}td{border-top:1px solid #e0e7e6}td:first-child{font-weight:600;white-space:nowrap}
.rental td:nth-child(2),.rental td:last-child{white-space:nowrap}.rental td:nth-child(2){font-size:14px}
input,button,select{font:inherit;padding:5px;border:1px solid #b3c8c6;background:white;color:#173d38;border-radius:5px}
button{cursor:pointer;padding:6px 13px}button:hover{background:#d7f2e8}input[type=number]{width:93px}
input[type=checkbox]{accent-color:#076756}.on{background:#f1fbf6}.note{color:#49646b;font-size:14px}
#out{color:#065e51;font-weight:600}#out.over{color:#ad380b}.box p{margin:8px 0 0}
@media print{body{background:white;font-size:10pt}button{display:none}table{min-width:0}tr{break-inside:avoid}header{background:white;color:black;padding:0}header p,small{color:#444}.scroll{overflow:visible}}
</style>
<header><div><small>SPLATGAIN　 /　 IROS 2027　 ·　 北京时间</small>
<h1>前两阶段验收 · 训练日程与用卡试算</h1><p>12 月 16–17 日集中开发　·　17 日 23:59 前验收　·　2 月 22 日目标完稿</p>
<p>当前建议先用本机。12 月 19 日是可选窗口，22 日仅备用。未预约或启动付费任务。</p></div></header>
<main>
<h2>准备多少卡时</h2>
<div class="stats"><div>通过验收后可选<b>单卡 48 GB 短测</b></div><div>已选批次合计<b id="hours"></b></div><div>预计 GPU 租金<b id="fee"></b></div></div>
<div class="box"><div class="row"><button data-n="1">只算试跑</button><button data-n="3">算至年底</button>
<button data-n="4">含主实验</button><button data-n="5">含机动</button>
<label>统一单价 <input id="all" type="number" min="0" step="0.01" placeholder="元／卡时"></label>
<button id="apply">填入各批</button></div></div>
<div class="rental">@WINDOWS@</div>
<p class="note">可分批填入不同型号的实际单价，本机免费填 0。按单卡计费，不含主机、存储、传输、最低计费单位或折扣。页面不联网，不会向租用平台下单。</p>
<h2>实测步速能否赶上计划窗口</h2>
<div class="box"><div class="row">
<select id="phase" aria-label="试算批次"><option value="1">P1 初筛</option><option value="2">P2 容量</option><option value="3">P3 消融</option></select>
<label>总更新步数 <input type="number" min="1" id="steps" value="27000"></label>
<label>秒／步 <input type="number" min="0" id="speed" step="0.01" placeholder="实测数"></label>
<label>附加时间 % <input type="number" min="0" id="extra" value="25"></label></div>
<p id="out"></p><p class="note">按一张卡顺序跑完估算。不同模型步速不同时，按更新步数加权平均。附加时间包括验证、快照、冷启动和传输，默认 25% 仅作估算。</p></div>
<h2>12 月逐日工作</h2>@DAYS@
<h2>1–2 月里程碑</h2>@WEEKS@
<p class="note">依据当前仓库 docs/IROS_SYSTEM.md 生成。3 月 1 日为 IEEE RAS 日历所列截稿日，最终时区与要求另核对。</p>
</main><script>
const $=id=>document.getElementById(id),boxes=Array.from(document.querySelectorAll('.use'));
const costs=Array.from(document.querySelectorAll('.price')), money=x=>'¥'+x.toFixed(2);
function recalc(){
 let lo=0,hi=0,a=0,b=0,missing=false;
 boxes.forEach((box,i)=>{
  const row=box.closest('tr'),p=costs[i],valid=p.value!==''&&Number.isFinite(p.valueAsNumber)&&p.valueAsNumber>=0;
  const u=+box.dataset.lo,v=+box.dataset.hi;
  row.classList.toggle('on',box.checked);
  row.querySelector('.item').textContent=valid?money(u*p.valueAsNumber)+'–'+money(v*p.valueAsNumber):'—';
  if(box.checked){lo+=u;hi+=v;if(valid){a+=u*p.valueAsNumber;b+=v*p.valueAsNumber}else missing=true}
 });
 $('hours').textContent=lo+'–'+hi+' 卡时';$('fee').textContent=missing?'待填实际单价':money(a)+'–'+money(b);
 const t=$('steps').valueAsNumber,s=$('speed').valueAsNumber,x=$('extra').valueAsNumber;
 const index=+$('phase').value,h=+(boxes[index].dataset.hi),need=t*s*(1+x/100)/3600;
 const valid=t>0&&Number.isInteger(t)&&s>0&&x>=0&&Number.isFinite(need);
 $('out').classList.toggle('over',valid&&need>h);
 $('out').textContent=valid?'预计 '+need.toFixed(2)+' 卡时，窗口 '+h+' 小时。'+(need>h?'超出 '+(need-h).toFixed(2)+' 小时，请重新排期。':'可放入本次窗口。'):'输入实测秒数、正整数步数和非负附加比例。';
}
document.querySelectorAll('[data-n]').forEach(b=>b.onclick=()=>{boxes.forEach((x,i)=>x.checked=i<+b.dataset.n);recalc()});
$('apply').onclick=()=>{if($('all').valueAsNumber>=0){costs.forEach(x=>x.value=$('all').value);recalc()}};
$('phase').onchange=()=>{$('steps').value=[0,27000,90000,60000][+$('phase').value];recalc()};
document.addEventListener('input',recalc);recalc();
</script></html>"""


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output",type=Path,required=True)
    dest = p.parse_args().output
    html = build()
    dest.parent.mkdir(exist_ok=True,parents=True)
    with dest.open("x",encoding="utf8",newline="") as out:
        out.write(html)
