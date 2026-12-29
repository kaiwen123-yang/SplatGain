"""Check exact peak-only withdrawal, histogram controls and real map quality."""
import argparse
import os
import json
from statistics import mean
from pathlib import Path
from experiments.v7_arbitrate_grid import ARMS,STAGE,ORIGINS,TESTS
from experiments.v7_virtual_check import table
from experiments.v7_inner_check import validate_scores
from experiments.v7_compare import SCENES
from experiments.v7_protocol import PLACE
from experiments.v7_results import read,verify_group,PUBLIC,sha


def check(d,root):
    changes=table(read(d/"withdrawal_change.csv"))
    assay=table(read(d/f"assay_{STAGE}.csv"))
    assert len(changes)==8*(len(ARMS)-3)and len(assay)==4*(len(ARMS)+4)
    if root:
        from experiments.v7_arbitrate import donors
        from splatgain.v7_lock import opacity
        from splatgain.v7_barrier import replace_opacity
        import numpy as np
        verify_group(root,STAGE,16)
        verify_group(root,"assay_"+STAGE,4)
        assert changes==table([t for s in (*SCENES,*PLACE)for t in read(d/f"withdrawal_change_{s}.csv")])
    for mode,names in (("direct",SCENES),("inner",PLACE)):
        maps=table(read(d/f"{STAGE}_{mode}_maps.csv"))
        reference=table(read(d/f"halo_field_{mode}_maps.csv"))
        baseline=table(read(d/f"aperture_field_11_{mode}_maps.csv"))
        rows=read(d/f"{STAGE}_{mode}.csv")
        scores=validate_scores(rows,names,ARMS)if mode=="inner"else table(rows)
        assert len(maps)==4*len(ARMS)and len(scores)==4*(len(ARMS)+(mode=="direct"))
        for s in names:
            assert maps[s,"candidate"]["field"]==reference[s,"candidate"]["field"]
            assert maps[s,"protected"]["field"]==reference[s,"protected"]["field"]
            assert maps[s,"network"]["field"]==baseline[s,"joint_direct"]["field"]
            for a in ("gain","coverage"):
                assert maps[s,a+"_target"]["field"]==reference[s,"colour_"+a]["field"]
            if root:
                folder=root/STAGE/mode/"maps"/s
                records=json.loads((folder/"sealed.json").read_text())
                assert [maps[s,a]for a in ARMS]==[{k:str(v)for k,v in t.items()}for t in records]
                src=root/STAGE/"direct/results"/f"panel_{s}.csv"if mode=="direct"else d/f"{STAGE}_inner_{s}.csv"
                assert [r for r in rows if r["scene"]==s]==read(src)
                if mode=="direct":
                    assert [r for (p,k),r in assay.items()if p==s]==[dict(mode=mode,**v)for v in read(d/f"assay_{STAGE}_{mode}_{s}.csv")]
                for name,start,end in donors(s):
                    assert (folder/(name+"_source.sgx")).read_bytes()==start
                    assert (folder/(name+"_target.sgx")).read_bytes()==end
                    old=opacity(start).astype(int)
                    target=opacity(end).astype(int)
                    for method in TESTS:
                        arm=name+"_"+method
                        f=folder/(arm+".sgx")
                        code=f.read_bytes()
                        peaks=opacity(code)
                        assert sha(f)==maps[s,arm]["field"]and replace_opacity(start,peaks)==code
                        assert (np.minimum(target,old)<=peaks).all()and (peaks<=np.maximum(target,old)).all()
                        delta=peaks-old
                        assert int(abs(delta).sum())==int(changes[s,arm]["total"])
                        if method=="cover":
                            histogram=np.bincount(delta+255,minlength=511)
                        if method=="shuffled":
                            np.testing.assert_array_equal(histogram,np.bincount(delta+255,minlength=511))
            for name in ORIGINS:
                assert all(changes[s,name+"_cover"][k]==changes[s,name+"_shuffled"][k]for k in ("less","more","net","total"))
                assert changes[s,name+"_raise_only"]["less"]==changes[s,name+"_reduce_only"]["more"]=="0"
            for a in ARMS:
                q=scores[s,a]
                before=scores[s,"compact"if mode=="direct"else "protected"]
                assert all(q[k]==before[k]for k in ("views","valid","obj3_n","obj7_n"))
                assert int(q["net"])==int(q["gained"])-int(q["harmed"])==int(q["ok10"])-int(before["ok10"])
        for a in ARMS:
            def total(k,x=a):
                return sum(int(scores[s,x][k])for s in names)
            def change(k):
                return total(k)-total(k,"candidate")
            def avg(k):
                return round(mean(float(scores[s,a][k])for s in names),6)
            narrow=[]
            if mode=="direct":
                for radius,count in ((3,1214),(7,5870)):
                    assert sum(int(assay[s,a][f"r{radius}_n"])for s in names)==count
                narrow=[sum(int(assay[s,a][k])for s in names)for k in ("r3_shape","r7_shape","r3_center")]
            print(mode,a,total("obj3_hit"),total("obj7_hit"),*narrow,
                  *[change(k)for k in ("ok10","miss","close","distant")],
                  *[avg(k)for k in ("ok10_pct","ok2_pct","lpips")])


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--live",action="store_true")
    opt=p.parse_args()
    root=Path(os.environ["SG_RUN"])if opt.live else None
    check(root/"results"if root else PUBLIC,root)
