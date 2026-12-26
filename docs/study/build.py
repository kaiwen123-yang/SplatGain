"""Reconcile the typeset cells with the archived summaries, then render a review copy."""
import csv
import hashlib
import re
from argparse import ArgumentParser
from functools import lru_cache
from pathlib import Path

DIR = Path(__file__).resolve().parent
ROOT = DIR.parents[1]
CSV_ROOT = ROOT/"results"
TUM = ("1_desk","1_desk2","1_xyz","1_room")
EXTRA = ("plant_3","mannequin_7","kidnap_1","einstein_1","desk_changing_1")


@lru_cache(maxsize=None)
def data(name):
    with (CSV_ROOT/(name+".csv")).open(encoding="utf8") as f:
        return list(csv.DictReader(f))


def lookup(source,**keys):
    row, = [v for v in data(source) if all(v[k]==str(x) for k,x in keys.items())]
    return row


def values(row,cols):
    return [float(row[k]) for k in cols.split()]


def extra_table():
    result = []
    for name in EXTRA:
        def q(mode,a):
            return lookup("eth/additional/scores",scene=name,arm=a,mode=mode)
        given,automatic = q("known","once4"),q("sensor","once4")
        e = [x for x in data("eth/additional/scores") if x["mode"]=="sensor" and x["scene"]==name and x["arm"]=="go"]
        last = data(f"eth/additional/{name}_sensor_attempts")[-1]
        assert int(last["accepted"])==len(e)
        result.append([int(automatic["views"]),f'{given["written"]}/{given["planned"]}',
               float(given["ok10_pct"]),f'{automatic["written"]}/{automatic["planned"]}',float(automatic["ok10_pct"]),
               float(q("sensor","signed")["ok10_pct"]),float(e[0]["ok10_pct"]) if e else "failed"])
    return result


def tables():
    # Each returned row corresponds to one named estimator in the displayed order.
    t = []
    cases = ("clean","pose","hole","both","old","old_pose")
    a,b = "v3z/factorial","v3z/controlled"
    rows = []
    for source,arm in ((a,"frozen"),(a,"old"),(a,"new"),(b,"first_sequential"),(b,"first_joint"),
                       (b,"relinearized"),(b,"attention"),(b,"pool")):
        rows.append([float(lookup(source,view="fixed",arm=arm,case=x)["ok10_pct"]) for x in cases])
    t.append(rows)
    t.append([values(lookup("v3z/continuous_summary",color="polished",arm=x),
                "ok2_pct ok10_pct edge10_pct mae_cm miss_pct ssim lpips")
              for x in ("first_sequential","first_joint","sequential","relinearized","pool","attention","no_preview")])
    t.append([values(lookup("v3z/paired_guard/guard_analytic_summary",arm=x),
                "violations rmse_cm ok2_pct ok10_pct edge10_pct mae_cm")
              for x in ("off_off","off_on","on_off","on_on")])
    rows = []
    for x in ("fusion","photo3","once4","photo4","net4","photo5","go"):
        r = lookup("v3z/clock_spacing_summary",arm=x)
        rows.append(values(r,"process_s prepared_s ok10_pct mae_cm psnr ssim lpips")+[float(r["output_bytes"])/1.e6])
    t.append(rows)
    t.append([values(lookup("v3z/detail_summary",arm=x,mode="estimated"),
                 "ok10_pct r3_ok10_pct r3_side_false_pct edge10_pct ssim lpips")
              for x in ("uniform","thin","wide","both")])
    rows = []
    for arm in ("limit_ddd","limit_ddd_median","limit_full","limit_full_median","limit_attention"):
        q = lookup("v3z/ridge_private",scene="all",arm=arm)
        if arm=="limit_attention":
            r = lookup("v3x/private_quality",fold=0,arm=arm)
        else:
            r = lookup("v3y/local",fold=0,arm=arm.removesuffix("_median"),
                       mode="weighted" if arm.endswith("_median") else "native")
        rows.append(values(q,"ok10_pct r3_ok10_pct r3_side_false_pct")+values(r,"mae_cm ssim lpips"))
    t.append(rows)
    rows = []
    for mode in ("known","sensor"):
        for s in ("cables_3","camera_shake_1","planar_2","large_loop_1"):
            r = lookup("eth/summary",scene=s,arm="direct",mode=mode)
            g = lookup("eth/summary",scene=s,arm="go",mode=mode)
            rows.append(["Given" if mode=="known" else "Estimated",r["written"]+"/"+r["planned"]]+
                      values(r,"views ok10_pct ok2_pct miss_pct psnr")+[float(g["ok10_pct"])])
    t.append(rows)
    rows = []
    for s in ("camera_shake_1","large_loop_1"):
        for lane in ("overlap_old","overlap_new","adjusted"):
            q = lookup("eth/recovery/comparison",scene=s,arm="direct",lane=lane)
            h = lookup(f"eth/recovery/{s}_poses",lane=lane)
            rows.append([int(q["written"]),float(h["anchored_rmse_cm"])]+
                        values(q,"ok10_pct ok2_pct edge10_pct miss_pct lpips"))
    t.append(rows)
    t.append([values(lookup("v3aa/summary",arm=x),"ok10_pct ok2_pct edge10_pct miss_pct mae_cm ssim lpips")
              for x in ("signed","plain","pool","external","fixed","blank","direct","sensor")])
    rows = []
    for x in ("native4once","python4once","native4","native3","fusion","go"):
        old = lookup("v3ab/clock_timed_summary",arm=x)
        r = lookup("v3ab/clock_repeated_summary",arm=x)
        cpu = lookup("v3ab/repeated_cpu",arm=x)
        rows.append([float(old["process_s"]),float(r["process_s"]),float(cpu["cpu_s"]),float(r["peak_sampled"]),
                     float(r["output_bytes"])/1.e6,float(r["ok10_pct"])])
    t.append(rows)
    rows = []
    for x in ("native4once","go","retain","scaled","denser","half","full"):
        if x in ("native4once","go"):
            r = lookup("v3ab/clock_repeated_summary",arm=x)
            w = 160
        else:
            r = lookup("v3ad/control/summary",variant=x)
            w = int(r["width"])
        rows.append([w]+values(r,"ok10_pct edge10_pct mae_cm miss_pct psnr ssim lpips"))
    t.append(rows)
    t.append([values(lookup("v3ae/summary",arm=x),
                "ok10_pct ok2_pct miss_pct edge10_pct r3_ok10_pct r3_side_false_pct net")
              for x in ("base","all","action","sequential","joint","more")])
    rows = []
    for name in ("orb8","orb4","orb2","orb_dense","sift8"):
        r = lookup("v3ad/panel",variant=name,method="ours")
        g = lookup("v3ad/panel",variant=name,method="go")
        rows.append(values(r,"front_s chain_s ate_cm ok10_pct miss_pct ssim")+values(g,"ok10_pct ssim"))
    t.append(rows)
    return t


def verify(complete=True):
    source = (DIR/"manuscript.typ").read_text("utf8")
    expected = tables()
    if complete:
        expected.append(extra_table())
    blocks = re.findall(r"^#tab\(.*?^\)",source,re.M|re.S)
    if len(blocks)!=len(expected):
        raise ValueError(("table count",len(blocks),len(expected)))
    errors,checked = [],0
    for t,(body,entries) in enumerate(zip(blocks,expected,strict=True),1):
        contents = [re.findall(r"\[([^\]]*)\]",x) for x in body.splitlines() if x.strip().startswith("[")]
        for i,(line,items) in enumerate(zip(contents,entries,strict=True)):
            for col,(token,value) in enumerate(zip(line[1:],items,strict=True)):
                if isinstance(value,str):
                    ok = token==value
                else:
                    v = token.replace("−","-")
                    allowable = .500001*10**(-len(v.partition(".")[2])) if "." in v else 1.e-8
                    ok = abs(float(v)-value)<=allowable
                if not ok:
                    errors.append((t,line[0],col+1,token,value))
                checked += 1
    if errors:
        raise ValueError(errors)
    listed = re.findall(r'#evidence\("([^"]+)"\)',source)
    assert all((CSV_ROOT/name).is_file() for name in listed)
    tags = sorted(set(int(i) for i in re.findall(r"#cite\((\d+)\)",source)))
    cited = sorted(int(i) for i in re.findall(r"#(?:ax|entry)\((\d+),",source))
    assert tags==cited==list(range(1,16))
    illustrations = list(csv.DictReader((DIR/"examples.csv").read_text("utf8").splitlines()))
    for v in illustrations:
        old = lookup("v3y/film_focus",scene=v["scene"],index=v["pair"])
        assert all(v[k]==old[k] for k in ("split","original_pct","go_pct","ddd_pct","analytic_pct","learned_pct"))
    print(f"Checked {checked} data cells in {len(blocks)} tables, {len(set(listed))} linked data paths and {len(tags)} references.")
    return checked


def build(out):
    import typst
    import pymupdf
    verify()
    raw = typst.compile(str(DIR/"manuscript.typ"),root=str(ROOT),timestamp=1798243200)
    with pymupdf.open(stream=raw,filetype="pdf") as doc:
        if len(doc)!=13:
            raise ValueError(("unexpected pages",len(doc)))
        for i,page in enumerate(doc):
            txt = page.get_text()
            if len(txt.split())<340 or f"{i+1:02} " not in txt:
                raise ValueError(("pagination",i+1))
            for x0,y0,x1,y1,*_ in page.get_text("blocks"):
                if x0<30. or x1>582. or y0<7. or y1>790.:
                    raise ValueError(("outside page",i,x0,y0,x1,y1))
            assert "TODO" not in txt and "???" not in txt
        print("pages",len(doc),"linked annotations",sum(len(p.get_links()) for p in doc))
    with out.open("xb") as f:
        f.write(raw)
    print("bytes",len(raw),"sha256",hashlib.sha256(raw).hexdigest())


if __name__=="__main__":
    p = ArgumentParser()
    p.add_argument("--output",type=Path,help="create a new PDF at this path")
    args = p.parse_args()
    if args.output:
        build(args.output)
    else:
        verify()
