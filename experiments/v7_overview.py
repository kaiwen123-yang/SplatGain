"""One read-only snapshot of v7. No tmux starts, polling, image decoding, writes or credential access."""
import argparse
from datetime import datetime,timezone,timedelta
import hashlib
import json
import os
from pathlib import Path
import re
import subprocess
from experiments.v7_protocol import ACTORS,ORDER,SEEDS,HELD,arms,stages

PREFIX={"G":"owner","H":"comp","I":"rest","J":"consequence"}
EXTRA={"K":("aperture_fit",5),"L":("observed_fit",5),"M":("interdependent",4),
       "N":("countervalue",6),"O":("executed",6)}
J=("blind","both","joint","outer","pooled","unsupervised","local")
BASES=(
 ("registered maps","campaign","registered_campaign"),
 ("registered scores","heldscore","held_object"),
 ("revisit H","fieldH11","field_h_11"),
 ("revisit I","fieldI11","field_i_11"),
 ("revisit J original","earned11","earned_11"),
 ("revisit J repair","jtransfer11","earned_11"),
 ("two groups","compensate","compensation"),
 ("visibility","withdraw","withdrawal"),
 ("two fields","riskblend2","riskblend"),
 ("frame gaps","halomap","halo_field"),
 ("I cold","liveclock","live_compare"),
 ("K cold","kclock","k_cold"),
 ("service cold","serviceclock","session"),
 ("footprint","moments","moment_field"),
 ("registered layers","nearall","all_neighbors"),
 ("fixed rays","crossnear","neighbor_cross"),
 ("revisit parts","nparts","revisit_parts"),
 ("other writes","otherviews","other_views"),
 ("shape","sculpt","sculpt_field"),
 ("shape IDs","spositions","sculpt_positions"),
 ("new coverage","deposit","deposit_field"),
 ("coverage IDs","dpositions","deposit_positions"),
 ("gap caps","gapbudget","gap_field"),
 ("gap IDs","gappositions","gap_positions"),
 ("supported fit","surface","supported_field"),
 ("fit IDs","fitpositions","fit_positions"),
 ("footprint after fit","finishshape","finish_field"),
 ("final IDs","finishpositions","finish_positions"),
 ("old-surface policy","keepstudy","keep_field"),
 ("native feedback","krepeat","native_support"),
 ("executed targets","truecredit","physical_teacher"),
 ("quality transfer","returnquality","return_quality"),
 ("other-times writes","returnwatch","return_watch_build"),
 ("other-times reads","returnwatch","return_watch_score"),
 ("spread writes","spread72","spread_build"),
 ("spread reads","spread72","spread_score"),
 ("paired revisit geometry","losscross","loss_cross"),
 ("spread admission","spreadprotect","spread_protect"),
 ("paired moves","movepair","pair_shift"),
)


def sha(f):
    with f.open("rb")as stream:
        return hashlib.file_digest(stream,"sha256").hexdigest()


def read(f):
    return json.loads(f.read_text(encoding="utf8"))


def sessions():
    p=subprocess.run(["tmux","list-sessions","-F","#{session_name}"],text=True,capture_output=True)
    return {z[4:]for z in p.stdout.splitlines()if z.startswith("sg7-")}


def state(book,tag,live):
    status=book/(tag+".exit")
    if status.exists():
        n=status.read_text().strip()
        if n:
            return "exit_"+n
    return "tmux"if tag in live else "no_exit"


def job_info(book,tag,group,live):
    f=book/(group+".json")
    done=failed=-1
    if f.is_file():
        saved=read(f)
        done=len(saved.get("done",saved.get("success",{})))
        failed=len(saved.get("failed",{}))
    return dict(tag=tag,group=group,state=state(book,tag,live),done=done,failed=failed)


def trainings(book):
    result={}
    for family in (*ORDER,"J"):
        completed={}
        for seed in SEEDS:
            names=ACTORS[family]if family!="J"else J
            prefix=PREFIX[family]
            done=0
            for k in names:
                file=book/(prefix+("_local"if k=="local"else "_fit")+f"_{seed}_{k}.json")
                if file.exists():
                    rec=read(file)
                    assert rec["exit"]==0 and rec["outputs"]
                    done+=1
            completed[seed]=done
        result[family]=dict(receipts=sum(completed.values()),planned=21,per_seed=completed)
    for family,(tag,size)in EXTRA.items():
        completed={}
        for seed in SEEDS:
            files=list(book.glob(f"{tag}_{seed}_*_*.json"))
            ids=[]
            for f in files:
                rec=read(f)
                assert rec["exit"]==0 and rec["outputs"]
                ids.append(f.stem.split(f"{tag}_{seed}_",1)[1].split("_",1)[0])
            assert len(ids)==len(set(ids))<=size
            completed[seed]=len(ids)
        result[family]=dict(receipts=sum(completed.values()),planned=3*size,per_seed=completed)
    return result


def external(book):
    sealed=0
    expected=0
    counts={}
    for label,methods in stages():
        key="registered_evaluation_"+label.lower()
        n=0
        for s in HELD:
            f=book/(key+"_"+s+".json")
            if f.exists():
                rec=read(f)
                assert rec["exit"]==0 and rec["outputs"]
                n+=1
        sealed+=n*len(methods)
        expected+=len(HELD)*len(methods)
        counts[label]=n
    assert expected==len(HELD)*len(arms(False))
    def score(s):
        file=book/("held_object_"+s+".json")
        return int(file.exists()and read(file)["exit"]==0)
    return dict(objects_written=counts,internal_fields=sealed,internal_planned=expected,
                total_with_external=len(HELD)*len(arms()),subjects_scored=sum(score(s)for s in HELD))


def snapshot(root):
    book=root/"receipts"
    if not (book/"registered_campaign.json").exists():
        raise ValueError("SG_RUN is not the current v7 study")
    live=sessions()
    now=datetime.now(timezone(timedelta(hours=8))).strftime("%Y-%m-%d %H:%M:%S")
    jobs={name:job_info(book,tag,group,live)for name,tag,group in BASES}
    for j in SEEDS:
        for name,tag,group in (("K maps","kmaps","aperture_field_"),("L maps","lmap","observed_field_"),
                  ("M maps","mread","interaction_field_"),("J maps","payoff","payoff_"),
                  ("L applied","lapply","observed_apply_")):
            jobs[f"{name} {j}"]=job_info(book,tag+str(j),group+str(j),live)
        jobs[f"L/M revisit {j}"]=job_info(book,"realroute"+str(j),"measured_route_"+str(j),live)
        jobs[f"full neighbors {j}"]=job_info(book,"ntransfer"+str(j),"neighbors_route_"+str(j),live)
        jobs[f"N training {j}"]=job_info(book,"nfit"+str(j),"countervalue_"+str(j),live)
        jobs[f"N models {j}"]=dict(tag="naudit"+str(j),state=state(book,"naudit"+str(j),live))
        jobs[f"N maps {j}"]=job_info(book,"nmap"+str(j),"counter_field_"+str(j),live)
        jobs[f"N effects {j}"]=job_info(book,"nvalue"+str(j),"counter_values_"+str(j),live)
        jobs[f"N revisit {j}"]=job_info(book,"nreturn"+str(j),"counter_visit_"+str(j),live)
        jobs[f"O training {j}"]=job_info(book,"ofit"+str(j),"executed_"+str(j),live)
        jobs[f"O models {j}"]=dict(tag="oaudit"+str(j),state=state(book,"oaudit"+str(j),live))
        jobs[f"O maps {j}"]=job_info(book,"omap"+str(j),"executed_field_"+str(j),live)
        for family in ("N","O"):
            label="commonstart11"if j==11 and family=="N"else "common"+family+str(j)
            jobs[f"Common {family} {j}"]=job_info(book,label,"common_"+family.lower()+"_"+str(j),live)
        if j!=11:
            for name,tag,group in (("revisit H","fieldH","field_h_"),("revisit I","fieldI","field_i_"),
                                 ("revisit J","jtransfer","earned_")):
                jobs[f"{name} {j}"]=job_info(book,tag+str(j),group+str(j),live)
    for key in ("compfit","compaudit","restfit","restaudit","jfit","kaudit47","laudit47","maudit47",
               "fieldauditH11","compverify","withdrawtest","haloaudit","liveclockaudit","kclockaudit",
               "regaudit","naudit","crossverify","nrecheck11","sculptcheck","deptest","nunit","nctest","npilot",
               "gapverify","surfacecheck","finishcheck","keepcheck","trueaudit","ounit","opilot","krepeatunit"):
        jobs[key]=dict(tag=key,state=state(book,key,live))
    registry=external(book)
    registry["opened"]=(root/"object_study/registered/opened.json").exists()
    registry["exports"]={name:sha(root/f"results/{name}.csv")for name in
       ("registered_fields","registered_weights","registered_sources","registered_costs","held_object_scores")
       if (root/f"results/{name}.csv").is_file()}
    return dict(beijing=now,training=trainings(book),registered=registry,receipts=jobs,
            tmux=sorted(t for t in live if re.fullmatch("[a-zA-Z0-9_-]+",t)))


if __name__=="__main__":
    cli=argparse.ArgumentParser()
    cli.add_argument("--json",action="store_true")
    args=cli.parse_args()
    report=snapshot(Path(os.environ["SG_RUN"]))
    if args.json:
        print(json.dumps(report,ensure_ascii=False,allow_nan=False))
    else:
        print(report["beijing"],"Beijing. Child receipts only. tmux includes waiting tasks.")
        for key,t in report["training"].items():
            print(key,t["receipts"],"of",t["planned"],t["per_seed"])
        print("registration",json.dumps(report["registered"]))
        print("job  tmux-tag  exit-state  last-group-done  last-group-failed")
        for name,q in report["receipts"].items():
            print(name,q["tag"],q["state"],q.get("done",""),q.get("failed",""))
