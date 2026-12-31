"""Crosscheck key printed cells against the signed source tables and verify figure inputs."""
from ast import literal_eval
from hashlib import sha256
from pathlib import Path
import re
import os
import subprocess
import sys

DOC=Path(__file__).resolve().parent
ROOT=DOC.parents[2]
sys.path.insert(0,str(ROOT))
from experiments.v9_check import HERE,OLD,index,table


def compare(text,marker,first,keys,records,reader=None):
    block=text.split(marker,1)[1]
    rows=block.split("#matrix(",1)[1].split("\n#")[0]
    count=0
    for label,ref in records:
        wanted=[v for v in rows.splitlines()if '("'+label+'",' in v and (reader is None or '"'+reader+'"'in v)]
        assert len(wanted)==1,(marker,label)
        row=wanted[0]
        data=literal_eval(row[row.index('("'+label+'",'):].split(")")[0]+")")
        vals=data[first:]
        assert len(vals)==len(keys),(marker,label,vals,keys)
        for item,key in zip(vals,keys,strict=True):
            x=item.replace(",","")
            places=len(x.split(".")[1])if "." in x else 0
            v=float(ref[key])
            if abs(float(x)-v)>.50000001*10.**(-places):
                raise ValueError((marker,label,key,x,v))
            count+=1
    return count


def verify():
    if not __debug__:
        raise RuntimeError("enable assertions")
    brief=(DOC/"brief.typ").read_text(encoding="utf8")
    study=(DOC/"manuscript.typ").read_text(encoding="utf8")
    frame,=re.findall(r'#let frame = "([a-f0-9]{40})"',(DOC/"design.typ").read_text(encoding="utf8"))
    pictures=set(re.findall(r'#image\("([.][.]/[a-zA-Z0-9_./-]+)"',brief+study))
    assert len(pictures)>=3
    for name in pictures:
        rel=(DOC/name).absolute()
        canonical=Path(os.path.normpath(str(rel))).relative_to(ROOT)
        assert canonical.parts[0]=="results"
        blob=subprocess.check_output(["git","show",frame+":"+canonical.as_posix()],cwd=ROOT)
        assert sha256(blob).digest()==sha256(rel.read_bytes()).digest()
    n=0
    time=index(table(OLD/"prefetch_summary.csv"),"target group arm")
    n+=compare(brief,"*Table I.*",1,("seconds","mib","ok10_pct","ok2_pct","close_pct","distant_pct","miss_pct",
                 "psnr","ssim","lpips"),[(name,time["ahead","paired",a])for name,a in
                    (("GOFusion","go"),("SplatGain","ahead"))])
    assert int(time["ahead","paired","ahead"]["all_pass"])==7
    assert int(time["ahead","paired","ahead"]["over10"])==6
    spatial=index(table(HERE/"surface_summary.csv"),"group scene method mm arm")
    for a,b in (("Expected","expected"),("Ray band","band_ray")):
        n+=compare(brief,"*Table III.*",2,("precision5","recall5","f5","f2","far_front_per_k"),
                   [(label,spatial["paired","all",b,"20",k])for label,k in
                     (("GOFusion","go"),("SplatGain","ahead"))],reader=a)
    raw=index(table(HERE/"motion_summary.csv"),"group method width arm reader")
    n+=compare(study,"#head(19)",1,("ok10","ok2","close","miss","r3","psnr","lpips"),
                    [(t,raw["all",a,"640","mass","band_ray"])for t,a in
                     (("Tracker","tracker"),("Fixed range","fixed"),("Profile","profile"),
                     ("Image","image"),("Reversed time","reverse_fit"))])
    group=index(table(HERE/"partition_summary.csv"),"group reader method")
    names=("empty","analytic","equal","pool","plain","conditional")
    n+=compare(study,"#head(20)",1,names,[(t,{a:group[s,"core",a]["r3"]for a in names})for t,s in
                  (("Clean","clean"),("Noisy","noise"),("TUM","fr1"),("Corridor","corridor"))])
    office=index(table(HERE/"office_summary.csv"),"width reader sensor arm")
    n+=compare(study,"#head(21)",1,("ok10","ok2","close","miss","r3","r7","psnr","ssim","lpips"),
               [(l+" / "+name,office["640","band_ray",m,k])for l,m in (("Clean","clean"),("Noisy","noise"))
                  for name,k in (("GO","go"),("Mass","mass"))])
    passed=[int(v["all_pass"])for v in table(HERE/"office_decisions.csv")
            if v["width"]=="640"and v["reader"]=="band_ray"]
    assert len(passed)==8 and not any(passed)
    ordered=index(table(HERE/"order_summary.csv"),"group arm")
    keys=("base","shift","order","reverse","measured","both")
    n+=compare(study,"#head(23)",1,keys,[(label,{k:ordered[g,k]["ok2"]for k in keys})for label,g in
                 (("Clean","clean"),("Noisy","noise"),("TUM","fr1"),("Corridor","corridor"))])
    stable=index(table(HERE/"certificate_summary.csv"),"group stage")
    n+=compare(study,"#head(24)",1,("slots","physical","field_proved","field_proved_pct"),
                [(s,stable[k,"mid"])for s,k in (("Clean room","clean"),("Noisy room","noise"),
                  ("TUM","fr1"),("Corridor","corridor"),("Total","all"))])
    assert n==179
    solo=index(table(HERE/"shared_clip_summary.csv"),"target group site arm reader")
    fields=("seconds","speed","peak_mib","ok10","ok2","close","miss","ssim","lpips")
    n+=compare(study,"#head(25)",1,fields,[(s,solo[k,"shared","all",a,"expected"])for s,k,a in
                   (("GOFusion","profile","go"),("Original","original","original"),("Profile","profile","profile"))])
    assert n==206
    recent=index(table(HERE/"clock_summary.csv"),"target group arm")
    labels=("GOFusion","Original","Profile","Ahead","Quick","Image","Balanced")
    keys=("go","original","profile","ahead","quick","image","balanced")
    for label,k in zip(labels,keys,strict=True):
        item=recent["profile"if k=="go"else k,"paired",k]
        key=study.split("#head(26)",1)[1]
        cells=next(v for v in key.splitlines()if '("'+label+'",'in v)
        end=cells.rfind(',"')
        expected="—" if k=="go"else str(item["all_pass"])+"/20"
        assert cells[end+2:].split('"')[0]==expected
        n+=compare("#head(26)#matrix(\n"+cells[:end]+")","#head(26)",1,(
                   "seconds","speed","mib","ok10_pct","ok2_pct","close_pct","psnr","ssim","lpips"),[(label,item)])
    assert n==269
    joint=table(HERE/"joint_summary.csv")
    for scope,expected in (("paired",(57,22,9,32,0,0)),("all",(80,38,11,48,0,0))):
        totals=tuple(sum(int(q[k])for q in joint if q["scope"]==scope)for k in
                ("pairs","ten","budget","mean_pass","together_mean","every"))
        assert totals==expected
        keys=("pairs","ten","budget","mean_pass","together_mean","every")
        label="Screened" if scope=="paired" else "All rounds"
        n+=compare(study,"#head(27)",1,keys,[(label,dict(zip(keys,totals,strict=True)))])
    assert n==281
    serial=index(table(HERE/"series_summary.csv"),"arm reader group")
    page=study.split("#head(27)",1)[1].split("#pagebreak()",1)[0]
    for arm in ("go","original","profile","ahead"):
        data=serial[arm,"expected","all"]
        assert format(float(data["seconds"]),".3f")+" seconds" in page
        assert int(data["foreign"])>0 and int(data["unknown"])==0
        if arm in ("profile","ahead"):
            assert format(float(data["ratio"]),".2f")+"×" in page
            assert int(data["passes"])==2
    rows=index(table(HERE/"clip_summary.csv"),"target group site arm reader")
    q=rows["profile","clear","all","profile","expected"]
    assert int(q["passes"])==1 and format(float(q["speed"]),".2f")=="4.19"
    assert "4.19×"in brief and "4.19×"in study
    subsets=index(table(HERE/"recording_sensitivity.csv"),"phase arm reference group omit measure")
    for omit,expected in (("none","1.326"),("1_room","0.015")):
        q=subsets["v9","profile","original","complete",omit,"equal"]
        assert int(q["rounds"])==5 and format(float(q["ok2_pct"]),".3f")==expected
        assert expected+(" percentage points" if omit=="none" else " points") in study
        assert expected.lstrip("0") in brief
    changes=[v for (phase,arm,ref,group,omit,_),v in subsets.items()
             if (phase,arm,ref,group)==("v9","profile","go","complete") and omit!="none"]
    assert len(changes)==8
    for key in ("ok10_pct","ok2_pct"):
        assert format(min(float(r[key])for r in changes),".2f")+" points" in study
    print("checked",n,"printed values at their displayed precision and",len(pictures),"source images")


if __name__=="__main__":
    verify()
