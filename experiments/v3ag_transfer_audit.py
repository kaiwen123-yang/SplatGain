"""Recompute transfer eligibility, pair counts, signed wins and payloads from public rows."""
from pathlib import Path
from statistics import mean
import csv
import json
import sys

SCENES=("sfm_lab_room_1","sfm_bench","plant_scene_2","sofa_shake","table_4","mannequin_face_1")
ARMS=("native4once","extra_color","coarse_color","shared_color","continuous","discrete",
      "joint","plain","pool","external","go")
KEYS=("ok2_pct","ok10_pct","edge10_pct","miss_pct","mae_cm","close_pct","psnr","ssim","lpips",
      "r3_ok10_pct","r3_side_false_pct","r3_three_shape_pct","r7_three_shape_pct")


def verify(root):
    def table(f):
        with (root/(f+".csv")).open(encoding="utf8") as source:
            return list(csv.DictReader(source))
    tracks,external,files,scores,means,delta=[table(p) for p in
                                       ("tracks","external","models","scores","mean","contrasts")]
    assert len(tracks)==len(external)==12 and len(files)==len(scores)==132 and len(means)==22
    assert sum(int(q["integrated"]) for q in external)==717
    assert all(r["variant"]=="primary" and int(r["keyframes"])==int(r["integrated"])==int(r["writes"])
               and int(r["dropped"])==0 and int(r["clock_exact"])==1 and int(r["accepted"])==1 for r in external)
    assert sum(int(q["views"]) for q in scores)==8822
    index={(q["mode"],q["scene"],q["arm"]):q for q in scores}
    assert len(index)==132
    for model in files:
        h=index[model["mode"],model["scene"],model["arm"]]
        assert all(h[k]==x for k,x in model.items())
        assert abs(sum(float(h[k+"_pct"]) for k in ("ok10","close","miss","distant"))-100.)<1.e-8
        assert int(h["views"])+int(h["missing_ref"])==int(h["planned_views"])
        if h["arm"]!="go":
            assert int(h["bytes"])==16*int(h["points"])+72
    result={}
    for mode,submitted in (("known",401),("sensor",316)):
        for s in SCENES:
            nodes=[index[mode,s,a] for a in ARMS]
            for key in ("valid","views","queries","track","sensor","planned_views","writes","r3_count","r7_count"):
                assert len({q[key] for q in nodes})==1
            ext,=[q for q in external if (q["mode"],q["scene"])==(mode,s)]
            assert ext["sha"]==index[mode,s,"go"]["model"]
            assert int(ext["writes"])==int(nodes[0]["writes"])
        sizes={}
        for name in ARMS:
            block=[index[mode,s,name] for s in SCENES]
            q,=[r for r in means if (r["mode"],r["arm"])==(mode,name)]
            for key,total in (("writes",submitted),("valid",68713902),("planned_views",447),
                              ("views",401),("r3_count",2277),("r7_count",6396)):
                assert sum(int(v[key]) for v in block)==total
            for k in KEYS:
                list_= [float(v[k]) for v in block if v[k]!=""]
                assert len(list_)==int(q[k+"_n"])
                if list_:
                    assert abs(mean(list_)-float(q[k]))<1.e-8
            sizes[name]=dict(total_points=sum(int(v["points"]) for v in block),
                            mean_bytes=mean(int(v["bytes"]) for v in block),
                            within_external=sum(int(v["bytes"])<=int(index[mode,v["scene"],"go"]["bytes"]) for v in block))
        result[mode]=dict(writes=submitted,query_count=401,missing=46,sizes=sizes)
    assert len(delta)==2*11*len(KEYS)
    for entry in delta:
        mode,key=entry["mode"],entry["metric"]
        values=[]
        for s in SCENES:
            a,b=index[mode,s,entry["arm"]][key],index[mode,s,entry["control"]][key]
            if not a or not b:
                assert not entry[s]
                continue
            val=float(a)-float(b)
            assert abs(val-float(entry[s]))<1.e-8
            values.append(val)
        neg=key in ("miss_pct","mae_cm","close_pct","lpips","r3_side_false_pct")
        assert len(values)==int(entry["n"])
        assert sum(v<0. if neg else v>0. for v in values)==int(entry["wins"])
        loo=[mean(values[:k]+values[k+1:]) for k in range(len(values))]
        for k,v in (("low_without",min(loo)),("high_without",max(loo)),("mean",mean(values))):
            assert abs(float(entry[k])-v)<1.e-8
    return dict(fields=len(files),reads=8822,paired_differences=len(delta),modes=result)


if __name__=="__main__":
    assert __debug__
    dest=Path(sys.argv[1]) if len(sys.argv)>1 else Path(__file__).resolve().parents[1]/"results/v3ag/transfer"
    print(json.dumps(verify(dest),indent=2,allow_nan=False))
