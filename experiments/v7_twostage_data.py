"""Development readouts indexed by split, field and solver, with no image or trajectory data."""
from statistics import mean,median
from experiments.v7_reviewdata import SCENES,FIELDS


def optics(root,read):
    def get(k):
        path=root/(k+".csv")
        return read(path)if path.exists()else []
    def grouped(items,col,terms):
        return [sum(int(r[k])for r in items if all(r[a]==v for a,v in col.items()))for k in terms]
    loss={}
    tracked=get("k_trace")
    layers=get("virtual_trace")
    for radius in ("3","7"):
        for s in ("all",*SCENES):
            col=dict(radius=radius)
            if s!="all":
                col["scene"]=s
            chain=grouped(tracked,col,("n","local","selected_center","selected_all","supported","correct_choice",
                           "pass_center","pass_sides","grid","selected_direction_or_other"))
            alternatives=grouped(layers,col,("nearest_shape","pair_shape","dense_shape","alternate_shape","best_shape","diagonal"))
            assert chain==sorted(chain,reverse=True)
            loss[radius+"_"+s]=[chain,alternatives]
    assert loss["3_all"][0][0]==1214 and loss["7_all"][0][0]==5870
    observed={}
    for name in ("aperture","observed","interdependent","countervalue","executed"):
        for j in ("11","29","47"):
            values=get(name+("_"if name in ("interdependent","countervalue","executed")else "_fit_")+j+"_validation")
            if not values:
                continue
            out=[]
            for k in dict.fromkeys(r["kind"]for r in values):
                mixed=[r for r in values if r["kind"]==k and r["variant"]=="mixed"]
                real=[r for r in values if r["kind"]==k and r["variant"]=="real"]
                assert len(mixed)==len(real)==4
                matrix=grouped(mixed,{},tuple(f"c{i}{a}"for i in range(4)for a in range(4)))
                out.append([k,matrix,grouped(real,{},("rear_n","rear_hit","rear_pred","center_hit","side_hit")),
                      [round(mean(float(t[a])for t in mixed)*factor,6)
                              for a,factor in (("before_t",10),("after_t",10),("before_r",5),("after_r",5))]])
            observed[dict(aperture="K",observed="L",interdependent="M",countervalue="N",executed="O")[name]+" · "+j]=out
    sources={"写入中点":"virtual_map","扩展侧点":"halo_field","两端复核":"withdrawal"}
    for family,tag in (("K","aperture"),("L","observed"),("M","interaction")):
        for j in ("11","29","47"):
            sources[family+" · "+j]=tag+"_field_"+j
    extra={
        "终图与光学矩":("finish_field","network center__two geometric__two adaptive__source adaptive__two tight__two near__source near__two extended__two filled__two short__two"),
        "保留旧面":("keep_field","network near__end near__appearance near__half near__guard near__shared near__roll near__strict near__lock near__fixed"),
        "同写法 N · 11":("common_n_11","analytic__finish M__finish M_pool__finish L_outer__finish joint__finish pooled__finish outer__finish both__finish scrambled__finish passive__finish"),
        "组合监督 O · 11":("executed_field_11","joint_empty joint_flex joint_swapped pooled_flex outer_flex both_flex linear_flex misaligned_flex"),
        "单图光学矩":("moment_field","strict strict_twice_two strict_twice_duplicate network network_twice_two merge_twice"),
        "联合形状求解":("sculpt_field","strict network candidate_joint8 network_joint network_joint2 network_joint4 network_joint8 network_peak8 network_geometry8 network_observed8 network_joint8_boost strict_joint8"),
        "覆盖与补面":("deposit_field","network network_joint8 network_joint8__empty network_joint8__joint network_joint8__minimum network_joint8__front network_joint8__rear network_joint8__flat network_joint8__tint network_joint8__broad candidate_joint8__joint strict__joint"),
    }
    for seed in ("11","29","47"):
        extra["N · "+seed]=("counter_field_"+seed,"joint_direct joint_empty joint_flex joint_swapped pooled_flex outer_flex both_flex scrambled_flex passive_flex joint_calibrated joint_guard joint_test_ungated")
    sources.update({k:v[0]for k,v in extra.items()})
    sets={}
    for title,key in sources.items():
        direct=get(key+"_direct")
        inner=get("virtual_inner_scores"if key=="virtual_map"else key+"_inner")
        actual=get("assay_"+key)
        if not direct or not actual or not inner:
            continue
        fixed={(r["scene"],r["arm"]):r for r in actual}
        group={}
        for name,rows in (("fixed",direct),("inner",inner)):
            spec={}
            for r in rows:
                a=r["arm"]
                if title in extra and a not in ("candidate","protected")and a not in extra[title][1].split():
                    continue
                if a=="compact":
                    continue
                if key.startswith("aperture_field_")and a not in ("protected","candidate","geometry","geometry_strict","write",
                       "camera_zero","mute","old_only","birth_only","no_tracks")and not (a.startswith("joint_")or a.endswith(("_direct","_shared","_guard"))):
                    continue
                if key=="withdrawal"and not (a in ("protected","candidate","network")or a.endswith((
                    "_source","_target","_cover","_sensed","_shuffled","_barrier","_paired","_dual","_soft"))):
                    continue
                x=fixed[r["scene"],a]if name=="fixed"else r
                mask=("r3_shape","r3_n","r7_shape","r7_n","r3_center")if name=="fixed"else (
                         "obj3_hit","obj3_n","obj7_hit","obj7_n","flat3_damaged")
                spec.setdefault(a,{})[r["scene"]]=[int(x[y])for y in mask]+[
                    int(r[k])for k in ("miss","close","ok10")]+[round(float(r[k]),6)for k in ("ok10_pct","ok2_pct","psnr","lpips")]
            assert all(len(z)==4 for z in spec.values())and ("candidate"in spec or "network_joint8"in spec)
            group[name]=spec
        sets[title]=group
    native={}
    for q in get("k_system_scores"):
        native.setdefault(q["arm"],{})[q["scene"]]=[round(float(q[k]),6)for k in FIELDS]
    timed=[]
    for tag,run,value in (("K","k_cold","k_cold_scores"),("I","live_time","live_quality")):
        rec=get(run)
        scores=get(value)
        if not rec or not scores:
            continue
        assert len(rec)==len(scores)==(36 if tag=="K"else 64)
        for name in dict.fromkeys(r["arm"]for r in rec):
            group=[r for r in rec if r["arm"]==name]
            quality=[r for r in scores if r["arm"].startswith(name+"_")]
            # Exact arm plus numeric repetition, avoiding prefix collisions.
            quality=[r for r in quality if r["arm"].rsplit("_",1)[0]==name]
            assert len(quality)==len(group)
            if tag=="K":
                clock=sum(median(float(t["process_s"])for t in group if t["scene"]==s)for s in native["joint6"])
            else:
                clock=median(float(q["process_s"])for q in group if q["slot"]=="0")
            timed.append([tag,name,round(clock,6),max(float(t["peak_mib"])for t in group),
                      sum(1 for t in group if (tag=="K"or t["slot"]=="0")and int(t["foreign"])+int(t["unknown"])>0),
                      *[round(mean(float(v[k])for v in quality),6)for k in FIELDS]])
    sensitivity=[[r["arm"],int(r["pairs"]),int(r["ten"]),float(r["median"]),float(r["sum_medians"])]
                for r in get("k_sensitivity") if r["quiet_only"]=="1"and r["omit"]=="none"]
    pooled={}
    for t in get("held_totals"):
        if t["arm"]in ("protected","candidate","analytic","analytic_direction","go160","go640")or (
           t["arm"].startswith("I_")and t["arm"].endswith("_primary")):
            pooled.setdefault(t["location"],{})[t["arm"]]=[None if t[k]=="NA"else float(t[k])for k in
                ("narrow3","narrow7","object2","object10","geometry2","geometry10","missing","near","psnr","lpips")]
    return dict(loss=loss,optical=sets,measured=observed,compiled=native,clockPairs=timed,weighted=pooled,sensitivity=sensitivity)
