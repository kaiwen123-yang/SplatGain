"""Check identical input fields, peak-only writes, fixed profiles and exact full-map changes."""
from pathlib import Path
import json
import argparse
import os
from statistics import mean
from experiments.v7_inner_check import validate_scores
from experiments.v7_protocol import PLACE
from experiments.v7_compare import SCENES
from experiments.v7_virtual_spec import DESIGNS,ARMS,STAGE,INNER
from experiments.v7_results import PUBLIC,read,sha,verify_group


def table(data):
    result={(q["scene"],q["arm"]):q for q in data}
    assert len(result)==len(data)
    return result


def check(d,root):
    actions=table(read(d/"virtual_edits.csv"))
    assert len(actions)==8*(len(ARMS)-2)
    subset=[t for t in read(d/("assay_"+STAGE+".csv"))if t["arm"]in ARMS]
    fixed=table(subset)
    assert len(fixed)==4*len(ARMS)
    if root:
        for group,n in ((STAGE,8),(INNER,8),("assay_"+STAGE,4)):
            verify_group(root,group,n)
        assert list(actions.values())==[r for s in (*SCENES,*PLACE)for r in read(d/f"virtual_edits_{s}.csv")]
        assert read(d/("assay_"+STAGE+".csv"))==[dict(mode="direct",**r)for s in SCENES for r in read(d/("assay_"+STAGE+"_direct_"+s+".csv"))]
    for scenes,prefix,base in ((SCENES,STAGE+"_direct","route_eval_direct"),(PLACE,INNER,"inner")):
        dev=scenes==PLACE
        maps=table(read(d/(prefix+"_maps.csv")))
        originals=table(read(d/(base+"_maps.csv")))
        file=lambda name:d/(name+("_scores"if dev else "")+".csv")
        scores=read(file(prefix))
        refs=table(read(file(base)))
        index=validate_scores(scores,scenes,ARMS)if dev else table(scores)
        assert len(index)==4*(len(ARMS)+int(not dev))
        assert len(maps)==len(ARMS)*len(scenes)
        for s in scenes:
            if root:
                from splatgain.v7_barrier import replace_opacity
                from splatgain.v5_wire import TYPE
                from experiments.v7_virtual_map import inputs
                import numpy as np
                _,_,_,_,seeds,initial,raw=inputs(s)
                original=np.frombuffer(raw[40:-32],TYPE)["rgba"][:,0]
                folder=(root/INNER if dev else root/STAGE/"direct")/"maps"/s
                sealed=json.loads((folder/"sealed.json").read_text())
                assert [r["arm"]for r in sealed]==list(ARMS)
                assert [maps[s,a]for a in ARMS]==[{k:str(v)for k,v in r.items()}for r in sealed]
                if dev:
                    expected=read(d/(INNER+"_"+s+".csv"))
                else:
                    expected=read(root/STAGE/"direct/results"/("panel_"+s+".csv"))
                assert expected==[r for r in scores if r["scene"]==s]
            for arm in ARMS:
                row=index[s,arm]
                before=index[s,"protected"if dev else "compact"]
                assert row["valid"]==before["valid"]and row["views"]==before["views"]
                assert int(row["ok10"])-int(before["ok10"])==int(row["net"])==int(row["gained"])-int(row["harmed"])
                f=maps[s,arm]
                assert int(f["size"])==72+20*int(f["points"])
                if root:
                    p=folder/(arm+".sgx")
                    assert sha(p)==f["field"]
                if arm in ARMS[:2]:
                    origin=arm if dev or arm=="protected"else "enriched"
                    assert originals[s,origin]["field"]==f["field"]
                    assert all(row[k]==refs[s,origin][k]for k in ("sse","ok2","ok10","miss","obj3_hit","obj7_hit"))
                    continue
                q=actions[s,arm]
                assert q["points"]==f["points"]==maps[s,"candidate"]["points"]
                assert int(q["profiles"])==sum(int(q[k])for k in ("partial","incomplete","usable"))
                assert 0<int(q["anchors"])and int(q["old"])+int(q["added"])<=int(q["points"])
                group=DESIGNS[arm.rsplit("_",1)[0]].segment
                if group!="all":
                    assert int(q["added"if group=="old"else "old"])==0
                if root:
                    result=p.read_bytes()
                    peaks=np.frombuffer(result[40:-32],TYPE)["rgba"][:,0]
                    assert (peaks<=original).all()and replace_opacity(raw,peaks)==result
                    changed=peaks!=original
                    assert int(q["old"])==int(changed[:len(seeds)].sum())
                    assert int(q["added"])==int(changed[len(seeds):].sum())
        print(prefix,"3 7 fixed3 fixed7 center3 ok10 ok2 diff_miss diff_close lpips")
        for a in ARMS:
            def total(key,arm=a):
                return sum(int(index[s,arm][key])for s in scenes)
            def delta(k):
                return total(k)-total(k,"candidate")
            def full(k):
                return round(mean(float(index[s,a][k])for s in scenes),6)
            narrow=[]
            if not dev:
                for r,want in ((3,1214),(7,5870)):
                    assert sum(int(fixed[s,a][f"r{r}_n"])for s in scenes)==want
                narrow=[sum(int(fixed[s,a][k])for s in scenes)for k in ("r3_shape","r7_shape","r3_center")]
            print(a,total("obj3_hit"),total("obj7_hit"),*narrow,full("ok10_pct"),full("ok2_pct"),
                  delta("miss"),delta("close"),full("lpips"))


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--live",action="store_true")
    opt=parser.parse_args()
    root=Path(os.environ["SG_RUN"])if opt.live else None
    check(root/"results"if root else PUBLIC,root)
