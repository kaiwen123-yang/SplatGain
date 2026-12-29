"""Check equal batch timing scope, map identities and all quality frames for the live endpoint."""
import os
import argparse
from pathlib import Path
from statistics import mean,median
from experiments.v7_results import PUBLIC,TUM,read,verify_group,sha

ARMS=("go","i_low","i_full","i_anchor")


def check(d,root):
    times=read(d/"live_time.csv")
    scores=read(d/"live_quality.csv")
    lookup={(r["arm"],r["scene"]):r for r in scores}
    assert len(times)==len(scores)==len(lookup)==64
    baseline={r["scene"]:r for r in read(d/"stream_serial.csv")}
    fields={(q["scene"],q["arm"]):q for q in read(d/"deployed_fields.csv")}
    previous={q["scene"]:q for q in read(d/"stream_maps.csv")if q["arm"]=="serial"}
    if root:
        verify_group(root,"live_compare",5)
        from experiments.v7_live_clock import field
        assert scores==[q for s in TUM for q in read(d/f"live_view_{s}.csv")]
    entries={}
    i=0
    for j in range(4):
        order=TUM[j:]+TUM[:j]
        for pos,a in enumerate(ARMS[j:]+ARMS[:j]):
            current=times[i:i+4]
            i+=4
            assert sum(int(r["writes"])for r in current)==418
            assert all(len({r[k]for r in current})==1 for k in
                      ("process_s","peak_mib","cpu_s","host_bytes","samples","foreign","unknown"))
            assert float(current[0]["peak_mib"])>0 and int(current[0]["samples"])>0
            for slot,(s,r)in enumerate(zip(order,current,strict=True)):
                assert r["scene"]==s and r["arm"]==a and int(r["block"])==pos and int(r["slot"])==slot and int(r["rep"])==j
                assert all(baseline[s][k]==r[k]for k in ("sensor","camera","writes"))
                assert 0.<float(r["map_s"])<=float(r["ready_s"])<float(r["process_s"])
                t=lookup[f"{a}_{j}",s]
                assert all(t[k]==previous[s][k]for k in ("valid","views","queries"))
                assert t["field"]==r["map_id"]and t["points"]==r["points"]and t["size"]==r["size"]
                if a!="go":
                    assert all(fields[s,a][k]==r[k]for k in ("model","windows","anchor","engine"))
                    assert fields[s,a]["mapping_width"]==r["width"]
                if root:
                    assert sha(field(a,j,s,slot))==t["field"]
            entries[j,a]=current[0]
    for a in ARMS:
        results=[entries[j,a]for j in range(4)]
        quiet=[float(entries[j,"go"]["process_s"])/float(entries[j,a]["process_s"])for j in range(4)
            if all(entries[j,k]["foreign"]==entries[j,k]["unknown"]=="0"for k in ("go",a))]
        data=[lookup[f"{a}_{j}",s]for j in range(4)for s in TUM]
        print(a,"median_s",median(float(r["process_s"])for r in results),"peak_mib",max(float(t["peak_mib"])for t in results),
            "uncontested",len(quiet),median(quiet)if quiet else "NA",
            *[round(mean(float(t[k])for t in data),6)for k in ("ok10_pct","ok2_pct","miss_pct","close_pct","psnr","ssim","lpips")])


if __name__=="__main__":
    cli=argparse.ArgumentParser()
    cli.add_argument("--live",action="store_true")
    arg=cli.parse_args()
    root=Path(os.environ["SG_RUN"])if arg.live else None
    check(root/"results" if root else PUBLIC,root)
