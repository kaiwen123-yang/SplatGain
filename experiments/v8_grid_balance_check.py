"""Confirm the single problem solve independently of ordinary remapping differences."""
from experiments.v8_check import HERE,index,table
from experiments.v8_real_grid_check import OWN,READS


def verify():
    x,y=table(HERE/"grid_balance.csv")
    assert x["arm"]=="raw"and y["arm"]=="checked"
    flags=[v for v in table(HERE/"real_grid.csv")if v["arm"]=="odds"and float(v["equation"])>.001]
    f,=flags
    assert f["scene"]=="1_desk2"and f["width"]=="640"
    assert x["source_max"]==y["source_max"]==x["maximum"]==f["equation"]
    assert x["input_same"]==y["input_same"]=="0"
    assert x["calls"]==y["calls"]=="256"and x["over"]==y["retried"]=="1"
    assert x["retried"]==y["over"]=="0" and 0.<=float(y["maximum"])<=.001
    assert int(y["changed_vs_raw"])==10<int(x["changed_vs_original"])
    data=index(table(HERE/"grid_balance_read.csv"),"trial arm reader",[("raw","checked"),OWN,READS])
    for a in OWN:
        for r in READS:
            old,new=data["raw",a,r],data["checked",a,r]
            assert old["scene"]==new["scene"]==f["scene"]and old["width"]==new["width"]==f["width"]
            assert all(old[k]==new[k] for k in ("valid","views","ok10","miss","r3_hit","r7_hit","close"))
            assert int(new["ok2"])-int(old["ok2"])==(0 if a=="base"else -1 if r=="expected"else -2)
            assert abs(float(new["psnr"])-float(old["psnr"]))<.000002
    print("grid balance",x["maximum"],y["maximum"],len(data))


if __name__=="__main__":
    if not __debug__:
        raise RuntimeError("enable assertions")
    verify()
