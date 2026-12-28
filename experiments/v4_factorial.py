"""Split proposal and support effects on the same two-pass inputs. Publish only fold totals."""
import sys
from unittest.mock import patch
from experiments import v4_corridor as base
from experiments.v4_sources import *
from experiments.v4_queue import run
from experiments.v4_controls import save

MODES={"base":(0,"joint"),"insert":(1,"joint"),"bound":(2,"joint"),"late":(4,"joint")}
HOME=ROOT/"factorial"
ORIGIN=base.HOME


def build(n):
    d=HOME/str(n)
    parent=ORIGIN/str(n)
    d.mkdir(parents=True,exist_ok=True)
    for name in ("inputs.json","mav0","base","base.json"):
        f=d/name
        if not f.exists():
            f.symlink_to(parent/name,target_is_directory=(parent/name).is_dir())
        assert f.samefile(parent/name)
    base.build(n)
    before=json.loads((parent/"sealed.json").read_text())
    after=json.loads((d/"sealed.json").read_text())
    assert before["base"]==after["base"]
    for a,ref in (("insert","joint"),("bound","base"),("late","base")):
        for key in ("sensor","camera","owner","source","points","model","writes","fine_birth"):
            assert after[a][key]==before[ref][key]


def export(n):
    reference={q["arm"]:q for q in read(ROOT/"results"/("corridor_"+str(n)+".csv"))}
    def report(name,rows):
        for k in ("net","gained","harmed","valid","views","absent","r3_count","r7_count"):
            assert int(reference["base"][k])==rows[0][k]
        for k in ("ok10_pct","ok2_pct","close_pct","lpips","ssim"):
            assert abs(float(reference["base"][k])-float(rows[0][k]))<1.e-8
        save("factor_"+str(n),rows)
    with patch.object(base,"save",report):
        base.score(n)


def collect():
    from experiments.v4_audit import merge
    out=ROOT/"results"
    merge(out,"factor")
    rows=read(out/"factor.csv")
    cols=list(read(out/"holdout.csv")[0])
    assert len(rows)==12
    for i in (1,2,3):
        for k in ("valid","views","writes","absent"):
            assert len({r[k]for r in rows if int(r["fold"])==i})==1
    save("attribution",[{k:q[k]for k in cols}for q in rows])


def queue():
    jobs={}
    for n in "123":
        jobs["map"+n]=(set(),"v4_factorial",["map",n],["factorial/"+n+"/sealed.json"])
    maps=set(jobs)
    for n in "123":
        jobs["test"+n]=(maps,"v4_factorial",["score",n],["results/factor_"+n+".csv"])
    run("factorial",jobs,3)
    collect()


if __name__=="__main__":
    os.umask(0o077)
    cv2.setNumThreads(1)
    with patch.multiple(base,ARMS=MODES,HOME=HOME):
        if sys.argv[1:]:
            {"map":build,"score":export}[sys.argv[1]](int(sys.argv[2]))
        else:
            queue()
