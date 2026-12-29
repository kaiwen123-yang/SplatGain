"""Join the non-spatial per-section histories back to all original counts, including regressions."""
import os
import csv
import io
from pathlib import Path
import argparse
from collections import Counter,defaultdict
from experiments.v7_results import PUBLIC,read,verify_group
from experiments.v7_compare import SCENES
from experiments.v7_lineage_grid import SETS,items,status,classify

LOSS=("hit","center_absent","center_near","center_far","side_absent","side_near","side_far","low_gap")
KSTEPS=("local","selected_center","selected_all","supported","correct_choice","pass_center",
        "pass_sides","grid","selected_direction_or_other")
CRITERIA=("center","sides","depth","shape","depth2","gap","blocked","missing")
BEFORE="route_eval__enriched"


def counts(rows,key):
    out=Counter()
    for t in rows:
        code=int(t[key])
        assert 0<=code<256
        a,b,c=code&3,(code>>2)&3,(code>>4)&3
        assert not (code&128)or a==b==c==2
        out.update(dict(center=b==2,sides=a==c==2,depth=a==b==c==2,shape=status(code),
           depth2=bool(code&128),gap=bool(code&64),blocked=(a==1)+(c==1),missing=(a==0)+(b==0)+(c==0)))
    return out


def summary(rows,key):
    total=Counter(classify(int(v[key]))for v in rows)
    assert set(total)<=set(LOSS)and sum(total.values())==len(rows)
    original=selected(rows,BEFORE)
    current=selected(rows,key)
    new=current-original
    damaged=original-current
    return dict(n=len(rows),**{a:total[a]for a in LOSS},new=len(new),lost=len(damaged),
       sensor=sum(int(rows[i]["sensor"])for i in current),both_free=sum(int(rows[i]["evidence"])==3 for i in current),
       none_free=sum(int(rows[i]["evidence"])==1 for i in current),in_tiles=sum(int(rows[i]["k_stage"])>=3 for i in current),
       local=sum(int(rows[i]["k_stage"])>=1 for i in current))


def selected(rows,a):
    return {i for i,v in enumerate(rows)if status(int(v[a]))}


def check(d,root):
    trace=read(d/"trace.csv")
    clearance=read(d/"clearance.csv")
    layers=read(d/"k_trace.csv")
    op=read(d/"opacity.csv")
    render=read(d/"rays.csv")
    maps={tag:read(d/("assay_"+tag+".csv"))for tag in SETS}
    all_items=[("v6",None,None),("available",None,None),*items()]
    result=[]
    if root:
        verify_group(root,"lineage",4)
    for radius,n in ((3,1214),(7,5870)):
        def ident(t):
            return t["scene"],int(t["view"])
        def original(src,**match):
            group=[t for t in src if int(t["radius"])==radius and all(t[k]==v for k,v in match.items())]
            assert len(set(map(ident,group)))==len(group)
            return {ident(t):t for t in group}
        rows=read(d/f"lineage_{radius}.csv")
        assert len(rows)==n
        if root:
            assert rows==[v for s in SCENES for v in read(d/f"lineage_{radius}_{s}.csv")]
        by=defaultdict(list)
        for t in rows:
            assert int(t["radius"])==radius and int(t["v6_stage"])in range(6)and int(t["k_stage"])in range(10)
            assert int(t["evidence"])in range(4)and int(t["blocking"])in range(64)
            for key in ("coincident","same_scale","sensor","no_sensor"):
                assert int(t[key])in (0,1)
            by[ident(t)].append(t)
        raw=original(trace)
        clear=original(clearance)
        k=original(layers)
        assert set(by)==set(raw)==set(k)
        for key,group in by.items():
            assert len(group)==int(raw[key]["n"])
            assert [int(t["ordinal"])for t in group]==list(range(1,len(group)+1))
            for src,out in (("multi","coincident"),("same_scale","same_scale"),("sensor_shape","sensor"),("no_sensor","no_sensor")):
                assert sum(int(t[out])for t in group)==int(raw[key][src])
            for i,name in enumerate(("ridge","center","one","two","unique"),1):
                assert sum(int(t["v6_stage"])>=i for t in group)==int(raw[key]["joint_"+name])
            for i,name in enumerate(("insufficient","no_pass","one","both_free")):
                assert sum(int(t["evidence"])==i for t in group)==int(clear[key]["all_"+name])
            for i,name in enumerate(KSTEPS,1):
                assert sum(int(t["k_stage"])>=i for t in group)==int(k[key][name])
            for name,shifts in (("center",(2,)),("flank",(0,4))):
                item=original(op,role=name)[key]
                observed=Counter((int(t["blocking"])>>s)&3 for s in shifts for t in group)
                assert all(observed[i]==int(item[a])for i,a in enumerate(("lacking","occluded","mixed"),1))
        for s in SCENES:
            group=[q for q in rows if q["scene"]==s]
            for key,tag,arm in all_items:
                nums=counts(group,key)
                if tag:
                    ref,=[t for t in maps[tag]if t["scene"]==s and t["arm"]==arm and t["mode"]=="direct"]
                    assert all(nums[name]==int(ref[f"r{radius}_{name}"])for name in CRITERIA),(s,radius,key,nums)
                else:
                    samples=original(render,arm="twice"if key=="v6"else "candidate")
                    for v,z in by.items():
                        if v[0]!=s:
                            continue
                        amounts=counts(z,key)
                        assert all(amounts[name]==int(samples[v][name])for name in ("depth","center","sides","shape"))
        for s in ("all",*SCENES):
            group=[r for r in rows if s=="all"or r["scene"]==s]
            for key,tag,arm in all_items:
                result.append(dict(scene=s,radius=radius,arm=key,**summary(group,key)))
        for name in ("joint_direct","joint_shared","joint_guard","write"):
            sets=[selected(rows,f"aperture_field_{j}__{name}")for j in (11,29,47)]
            print(radius,name,*[len(a)for a in sets],len(set.intersection(*sets)),len(set.union(*sets)))
    return result


def publish(path,rows,write):
    f=io.StringIO()
    writer=csv.DictWriter(f,fieldnames=tuple(rows[0]),lineterminator="\n")
    writer.writeheader();writer.writerows(rows)
    raw=f.getvalue().encode("ascii")
    if write and not path.exists():
        path.write_bytes(raw)
    if write or path.exists():
        assert path.read_bytes()==raw


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--live",action="store_true")
    p.add_argument("--write",action="store_true")
    opts=p.parse_args()
    root=Path(os.environ["SG_RUN"])if opts.live else None
    d=root/"results"if root else PUBLIC
    data=check(d,root)
    publish(d/"lineage_summary.csv",data,opts.write)
    print(len(data),"summaries")
