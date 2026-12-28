"""Reopen the v4 panel's two published views, without selecting by v5 score."""
from experiments.v4_sources import *
from experiments.v5_data import OLD
from experiments.v4_controls import save
from splatgain.v5_wire import decode
from splatgain.v3x_compact import unpack


def main():
    import torch
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from experiments.v4_read import samples
    from experiments.eth_maps import draw,planes
    from splatgain.v3.metrics import ssim
    torch.set_num_threads(1)
    cv2.setNumThreads(1)
    preload()
    examples=(("1_room",39),("1_desk2",159))
    fig,axes=plt.subplots(2,4,figsize=(16,7.75),facecolor="#f4f6f9")
    fig.subplots_adjust(left=.023,right=.977,bottom=.116,top=.817,wspace=.036,hspace=.265)
    fig.text(.023,.935,"SplatGain    /    What changes at the same camera?",fontsize=22,weight="bold",color="#11283e")
    fig.text(.023,.885,"Two TUM views from the earlier v4 review   ·   same input trajectory   ·   v5 uses the analytic starting field   ·   seed 11",fontsize=12,color="#405d74")
    rows=[]
    for axes_row,(s,i)in zip(axes,examples,strict=True):
        _,T,c,d,K,geo,_,_=next(q for q in samples(s,"symmetric")if q[0]==i)
        valid=geo[0]
        a=OLD/"guarded"/s/"guard"
        previous=json.loads(a.with_suffix(".json").read_text())
        v5=ROOT/"competitive/maps"/s
        current,=[q for q in json.loads((v5/"sealed.json").read_text())if q["arm"]=="joint_11"]
        assert previous["sensor"]==json.loads((ROOT/"inputs"/s/"mapper.json").read_text())["sensor"]
        colors=[c]
        titles=[f"fr1/{s[2:]}   ·   {i}   /   RGB-D"]
        hits=[]
        for name,path,h,loader in [
            ("v4 protected",a/"field.sg16",previous["map_id"],unpack),
            ("v5 second",v5/"joint_11.sgx",current["field"],decode)]:
            assert sha(path)==h
            with torch.inference_mode():
                rgb,z=draw(planes(torch.from_numpy(loader(path.read_bytes())).cuda()),T,K,d.shape)
            hit=valid&(z>0)&(np.abs(z.astype("d")-d)<=.1)
            pct=100*hit.sum()/valid.sum()
            colors.append(rgb)
            hits.append(hit)
            titles.append(f"{name}   /   {pct:.2f}% within 10 cm")
            rows.append(dict(scene=s,index=i,arm=name,field=h,valid=int(valid.sum()),good=int(hit.sum()),
                          ssim=ssim(c.astype("f")/255.,rgb.astype("f")/255.)))
        change=np.zeros_like(c)
        change[:]=(16,34,51)
        change[~valid]=(63,75,88)
        change[hits[1]&~hits[0]]=(34,225,186)
        change[hits[0]&~hits[1]]=(255,114,59)
        colors.append(change)
        titles.append(f"Net change    {int(hits[1].sum())-int(hits[0].sum()):+,} pixels")
        for ax,im,title in zip(axes_row,colors,titles,strict=True):
            ax.imshow(im,interpolation="nearest")
            ax.set_title(title,fontsize=11,loc="left",color="#142e43",weight="semibold")
            ax.axis("off")
    from matplotlib.patches import Patch
    fig.legend(handles=[Patch(color=c,label=k)for k,c in zip(("Repaired","Damaged","Unchanged","Invalid reference"),
                   ("#22e1ba","#ff723b","#102233","#3f4b58"))],loc="lower left",bbox_to_anchor=(.017,.036),
                   ncol=4,frameon=False,fontsize=10)
    fig.text(.977,.066,"RGB © J. Sturm et al., TUM RGB-D Benchmark, CC BY 4.0",ha="right",fontsize=9,color="#526474")
    fig.text(.977,.039,"SplatGain renders and 10 cm depth transitions   /   fixed views, no best-of selection",ha="right",fontsize=9,color="#526474")
    fig.savefig(ROOT/"results/examples.png",dpi=115)
    save("examples",rows)


if __name__=="__main__":
    main()
