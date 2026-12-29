"""Additional result slices for the offline viewer. Build solely from versioned aggregate tables."""
from statistics import mean,median

PLAN={
 "route_eval":("G 原场与限制",["protected","enriched","analytic","joint_11","pooled_11","outer_11","local_11","coverage","ten"]),
 "partition":("逐层撤销",["set0","set1","set2","set4","set3","set5","set6","set7","only_rear","only_birth"]),
 "slope":("单轴方向",["protected","joint_locked","forward","centered","reverse","plain","split","confirmed",
                                "coupled","coupled_care"]),
 "renew":("跨圈证据",["original","target","uniform","permuted","split","posterior","posterior_care","keep_size","only_fill"]),
 "reconfirm":("跨圈单点效果",["gate_raw","gate_reference","gate_pooled","gate_joint","gate_shuffled",
                "gate_coverage","gate_stable","gate_either","half_raw","half_joint","prior_raw","prior_joint"]),
 "compensation":("跨圈双向修正",[tag+"_"+method for tag in ("gate_reference","gate_stable","prior_stable")
            for method in ("reference","merged","two","reliable","exact","raise_only","lower_only","fill","shuffle")]),
}
SCENES=("vista","vista_new","vista_b3","office")
LAPS=("lap1","lap2","lap3")
FIELDS=("ok10_pct","ok2_pct","miss_pct","close_pct","psnr","ssim","lpips")
OBJECT=("obj3_hit","obj3_n","obj7_hit","obj7_n","object_ok2","object_n","pattern3_damaged","pattern3_healed",
        "flat3_damaged","ring_near","net","harmed","miss","valid","ok10","ok2","close")
MODELS=("joint","pooled","outer","both","local")


def reviewed(base,reader):
    def get(stem):
        path=base/(stem+".csv")
        return reader(path)if path.exists()else []
    def iq(t,keys):
        return [int(t[k])for k in keys]
    def avg(data,keys):
        return [round(mean(float(r[k])for r in data),7)for k in keys]
    bank={}
    specs=dict(PLAN)
    specs["revisit_check"]=("跨圈有限提议",["anchor","initial","upper","down","up","both","supported","safe","clean","only_fix","old","front","light","swapped","barrier"])
    specs["measured_route_11"]=("L / M 重访",["anchor","initial","upper",*(k+"_"+m for k in ("L_joint","L_pooled","L_outer","M_joint","M_pooled","M_scrambled","M_none")for m in ("empty","full","safe"))])
    for family in ("h","i"):
        specs[f"field_{family}_11"]=(family.upper()+" 整图",["protected","analytic_direction","joint_primary",
             "pooled_primary","outer_primary","local_primary","joint_same","open","center","noold","nonew"])
    specs["earned_11"]=("J 跨视角效果",["protected","candidate","pooled_evidence","both_halves",
                    "joint_fixed","pooled_fixed","outer_fixed","joint_positive","joint_moving","joint_stable"])
    for stage,(title,chosen)in specs.items():
        probes=get("assay_"+stage)
        if not probes or not all(get(f"{stage}_{m}")for m in ("direct","prior")):
            continue
        variants={}
        for m in ("direct","prior"):
            source=get(f"{stage}_{m}")
            contest={(q["scene"],q["arm"]):q for q in source}
            output={}
            for a in ("compact",*chosen):
                assert all((s,a)in contest for s in (*SCENES,*LAPS)),(stage,a)
                lines=[q for q in probes if q["arm"]==a and q["mode"]==m]
                assert len(lines)==4
                view=[sum(int(r[k])for r in lines)for k in ("r3_center","r3_sides","r3_shape","r7_shape","r3_n","r7_n")]
                assert view[-2:]==[1214,5870]
                visits=[iq(contest[s,a],("gained","harmed","net","miss","close","new_front","valid"))for s in LAPS]
                physical=[contest[s,a]for s in SCENES]
                count=[sum(int(t[k])for t in physical)for k in ("obj3_hit","obj7_hit")]
                output[a]=dict(fixed=view,visits=visits,objects=count,quality=avg(physical,FIELDS))
            variants[m]=output
        bank[stage]=dict(title=title,items=variants)
    poses={}
    for name in ("prior_score","pose_rebuilt","returned_score"):
        data=get(name)
        if not data:
            continue
        poses[name]={}
        for arm in dict.fromkeys(t["arm"]for t in data):
            group=[t for t in data if t["arm"]==arm]
            poses[name][arm]={r["scene"]:iq(r,("ok10","valid","net","harmed","miss","close","ok2","r3_hit","r7_hit"))
                             +[round(float(r[k]),6)for k in ("psnr","lpips")] for r in group}
    studies={}
    for code in ("g","h","i"):
        for seed in ("11","29","47"):
            name=code+"_"+seed
            table=get("calibration_"+name+"_scores")
            if table:
                prefix=name.upper()+"_"
                case={}
                for arm in dict.fromkeys(t["arm"]for t in table):
                    lines=[r for r in table if r["arm"]==arm]
                    assert len(lines)==4
                    fields=tuple(OBJECT[i]for i in (0,1,2,3,4,5,6,8,9,14,13,12,15))
                    case[arm.removeprefix(prefix)]={r["scene"]:iq(r,fields)+[round(float(r[k]),6)for k in ("psnr","lpips")]for r in lines}
                studies[name]=case
    probes={}
    for seed in ("11","29","47"):
        data=get("intervene_"+seed)
        methods=[("joint","live"),("joint","nofront"),("joint","flatattention"),("joint","uniform"),
                 ("joint","mute"),("pooled","live"),("outer","live"),("local","live")]
        probes[seed]=[avg([r for r in data if r["kind"]==k and r["arm"]==v],
                        ("avg_precision","quality_ap","cause_macro","role_shift"))for k,v in methods]
    effects={}
    for code in ("g","h","i"):
        for seed in ("11","29","47"):
            data=get("effects_"+code+"_"+seed)
            if not data:
                continue
            for head in dict.fromkeys(q["head"]for q in data):
                selected=[x for x in data if x["variant"]=="mixed"and x["head"]==head]
                values={}
                for k in dict.fromkeys(q["kind"]for q in selected):
                    batch=[r for r in selected if r["kind"]==k]
                    assert len(batch)==4
                    counts=[sum(int(r[f"c{i}{j}"])for r in batch)for i in range(4)for j in range(4)]
                    values[k]=dict(matrix=counts,mm=avg(batch,("after_mm",))[0])
                effects[f"{code.upper()} {seed} "+("修图建议"if head=="policy"else "扰动恢复")]=values
    resolution={}
    grid=get("resolution_views")
    for a in ("low","half","full"):
        complete=[s for s in ("1_desk","1_desk2","1_xyz","1_room")if
                  len([q for q in grid if q["scene"]==s and q["arm"].startswith(a+"_go_")])==2]
        group={}
        for tag in ("go","sensor","links"):
            by={}
            for s in complete:
                data=[q for q in grid if q["scene"]==s and q["arm"].startswith(a+"_"+tag)]
                assert len(data)==(2 if tag=="go"else 1)
                by[s]=avg(data,FIELDS)
            group[tag]=by
        resolution[a]=group
    timing={}
    for code in ("g","h","i"):
        table=get("graph_packet_"+code)
        scores=get("graph_result_"+code)
        if not table or not scores:
            continue
        times={(r["scene"],r["round"],r["method"]):float(r["estimate_s"])for r in table}
        q={(r["scene"],r["arm"]):r for r in scores}
        for meth in ("dynamic","static","graph"):
            src=[r for r in table if r["method"]==meth]
            ratios=[times[r["scene"],r["round"],"dynamic"]/float(r["estimate_s"])for r in src]
            def change(k):
                return max(abs(float(q[r["scene"],meth+"_"+r["round"]][k])-
                   float(q[r["scene"],"dynamic_0"][k]))for r in src)
            timing[code.upper()+" · "+meth]=[median(float(r["estimate_s"])for r in src),
                  median(ratios),max(int(v["foreign"])for v in src),sum(int(r["changed"])for r in src),
                  *[change(k)for k in ("obj3_hit","obj7_hit","ok10_pct")]]
    held={}
    released=get("held_object_scores")
    if released:
        registry=get("registered_fields")
        assert len(released)==len(registry)==2310
        assert [(r["scene"],r["arm"])for r in released]==[(r["scene"],r["arm"])for r in registry]
        for row in released:
            a=row["arm"]
            if a in ("go160","go640","protected","candidate","analytic_direction","analytic")or a.endswith(("_same","_primary","_stereo")):
                fixed=tuple(OBJECT[i]for i in (0,1,2,3,4,5,8,9,14,13,12))
                held.setdefault(a,{})[row["scene"]]=iq(row,fixed)+[round(float(row[k]),6)for k in ("psnr","lpips")]
    return dict(groups=bank,poses=poses,studies=studies,probes=probes,effects=effects,held=held,
                resolution=resolution,networkTime=timing)
