"""Offline object-first statistics for the frozen 11-object evaluation. No model selection."""
import argparse
import csv
import io
import math
from statistics import mean
from experiments.v7_protocol import ACTORS,HELD,SEEDS,arms,EXTERNAL,ROOT_ARMS,EXTRA
from experiments.v7_results import PUBLIC,read
from experiments.v7_register_check import external

PLACES=tuple(dict.fromkeys(s.split("_",1)[0]for s in HELD))
COUNTS=("obj3_hit","obj3_n","obj7_hit","obj7_n","object_n","object_ok2","object_ok10","object_missed",
        "ring_n","ring_near","harmed","gained","miss","close","ok2","ok10","valid",
        *(f"{prefix}{radius}_{key}"for prefix in ("pattern","flat")for radius in (3,7)
          for key in ("n","damaged","healed")))
RATES={"narrow3":("obj3_hit","obj3_n"),"narrow7":("obj7_hit","obj7_n"),
       "object2":("object_ok2","object_n"),"object10":("object_ok10","object_n"),
       "object_miss":("object_missed","object_n"),"ring_close":("ring_near","ring_n"),
       "geometry2":("ok2","valid"),"geometry10":("ok10","valid"),
       "damage":("harmed","valid"),"gain":("gained","valid"),
       "missing":("miss","valid"),"near":("close","valid"),
       **{f"{p}{r}_{k}_pct":(f"{p}{r}_{k}",f"{p}{r}_n")for p in ("flat","pattern")
          for r in (3,7)for k in ("damaged","healed")}}
SCALARS=("mae_cm","psnr","ssim","lpips","points","size")
KEYS=(*RATES,*SCALARS)
DELTA=("narrow3","narrow7","object2","object10","object_miss","ring_close",
       "geometry2","geometry10","damage","missing","near","mae_cm","psnr","ssim","lpips",
       "pattern3_damaged_pct","flat3_damaged_pct","points")
SMALLER={"object_miss","ring_close","damage","missing","near","mae_cm","lpips",
         "pattern3_damaged_pct","flat3_damaged_pct","points"}


def location(scene):
    return scene.split("_",1)[0]


def ratios(q):
    rates={}
    for key,(a,b)in RATES.items():
        n,d=int(q[a]),int(q[b])
        if not 0<=n<=d:
            raise ValueError((key,n,d))
        rates[key]=100.*n/d if d else None
    for k in SCALARS:
        rates[k]=float(q[k])
        assert math.isfinite(rates[k])
    return rates


def average(values):
    terms=[v for v in values if v is not None]
    return mean(terms)if terms else None


def per_location(series,key):
    place=tuple(dict.fromkeys(location(s)for s in series))
    return {p:average(v[key]for s,v in series.items()if location(s)==p)for p in place}


def balance(series,key,drop=None):
    return average(v for p,v in per_location(series,key).items()if p!=drop)


def compare(x,y,key):
    if set(x)!=set(y):
        raise ValueError("unmatched objects")
    group={}
    for s,q in x.items():
        left,right=q[key],y[s][key]
        if (left is None)!=(right is None):
            raise ValueError("unpaired support")
        group[s]={key:None if left is None else left-right}
    places=per_location(group,key)
    obj=[t[key]for t in group.values()if t[key]is not None]
    sites=[v for v in places.values()if v is not None]
    reduced=[balance(group,key,k)for k in places]
    reduced=[q for q in reduced if q is not None]
    d=balance(group,key)
    if d is not None:
        assert math.isclose(d,balance(x,key)-balance(y,key),abs_tol=1.e-7,rel_tol=1.e-9)
    sign=-1 if key in SMALLER else 1
    return dict(delta=d,minimum=min(reduced,default=None),maximum=max(reduced,default=None),
                places=len(sites),places_better=sum(sign*v>1.e-10 for v in sites),
                places_worse=sum(sign*v< -1.e-10 for v in sites),
                objects=len(obj),objects_better=sum(sign*v>1.e-10 for v in obj),
                objects_worse=sum(sign*v< -1.e-10 for v in obj))


def pairs(seed):
    a=f"I_{seed}_joint_primary"
    for actor in ACTORS["I"][1:]:
        yield a,f"I_{seed}_{actor}_primary"
    for name in (*ROOT_ARMS,*EXTERNAL):
        yield a,name
    for variant in ("same","open","center","stereo",*(t.name for t in EXTRA)):
        yield a,f"I_{seed}_joint_{variant}"
    for family in ("G","H"):
        yield a,f"{family}_{seed}_joint_primary"
        for tag in ("pooled","outer","both","local"):
            yield f"{family}_{seed}_joint_primary",f"{family}_{seed}_{tag}_primary"


def build(d):
    external(d,None)
    scores=read(d/"held_object_scores.csv")
    fields=read(d/"registered_fields.csv")
    assert len(scores)==len(fields)==2310 and len(PLACES)==4
    raw={a:{}for a in arms()}
    for x,t in zip(scores,fields,strict=True):
        assert x["scene"]==t["scene"]and x["arm"]==t["arm"]
        raw[x["arm"]][x["scene"]]=dict(x,points=t["points"],size=t["size"])
    totals=[]
    scope=[]
    diffs=[]
    rates={}
    for a,series in raw.items():
        assert tuple(series)==HELD
        rates[a]=base={s:ratios(t)for s,t in series.items()}
        for name in ("all",*PLACES):
            scenes=[s for s in HELD if name=="all"or location(s)==name]
            subset={s:base[s]for s in scenes}
            sums={k:sum(int(series[s][k])for s in scenes)for k in COUNTS}
            sums.update({"with"+str(r):sum(int(series[s][f"obj{r}_n"])>0 for s in scenes)for r in (3,7)})
            totals.append(dict(arm=a,location=name,objects=len(scenes),**sums,
                               **{k:balance(subset,k)for k in KEYS}))
            rest={s:base[s]for s in HELD if name=="all"or location(s)!=name}
            scope.append(dict(arm=a,omit="none"if name=="all"else name,objects=len(rest),
                      sites3=sum(v is not None for v in per_location(rest,"narrow3").values()),
                      sites7=sum(v is not None for v in per_location(rest,"narrow7").values()),
                      **{k:balance(rest,k)for k in KEYS}))
    for j in SEEDS:
        for a,b in pairs(j):
            for k in DELTA:
                diffs.append(dict(seed=j,arm=a,control=b,metric=k,smaller=int(k in SMALLER),
                              **compare(rates[a],rates[b],k)))
    assert len(totals)==len(scope)==1050
    assert len(set((q["arm"],q["control"],q["metric"])for q in diffs))==len(diffs)
    return {"held_totals":totals,"held_omit":scope,"held_differences":diffs}


def encode(rows):
    f=io.StringIO()
    w=csv.DictWriter(f,fieldnames=tuple(rows[0]),lineterminator="\n")
    w.writeheader()
    for t in rows:
        w.writerow({k:("NA"if v is None else format(v,".10g")if isinstance(v,float)else v)for k,v in t.items()})
    return f.getvalue().encode("ascii")


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--write",action="store_true")
    args=p.parse_args()
    for key,rows in build(PUBLIC).items():
        path=PUBLIC/(key+".csv")
        payload=encode(rows)
        if args.write and not path.exists():
            path.write_bytes(payload)
        assert path.read_bytes()==payload
        print(key,len(rows))
