"""Post-delivery gaps. One fixed direction per jointly observed centre."""
import json
import os
import torch
import numpy as np
from experiments.v6_visibility import support
from experiments.v4_read import samples
from experiments.v4_reach import targets
from experiments.v4_controls import save
from experiments.v4_queue import ROOT,sha
from experiments.v4_sources import SCAN,preload,read
from experiments.v5_packets import BANK,inputs
from splatgain.v3z_edges import valid
from splatgain.v5_wire import decode

ARMS=("reference","compact","safe","twice","combined")


@torch.inference_mode()
def collect():
    from experiments.eth_maps import draw,planes
    torch.set_num_threads(1)
    preload()
    tracks={(r,a):[] for a in ARMS for r in (3,7)}
    for s in SCAN[1:]:
        _,z,k,poses,g=inputs(BANK/s)
        maps={"compact":planes(torch.from_numpy(g).cuda())}
        for a in ARMS[2:]:
            d=ROOT/("section"if a=="combined"else "agree")/"direct/maps"/s
            r,=[t for t in json.loads((d/"sealed.json").read_text())if t["arm"]==a]
            p=d/(a+".sgx")
            assert sha(p)==r["field"]
            maps[a]=planes(torch.from_numpy(decode(p.read_bytes())).cuda())
        for i,T,c,d,K,geo,ctx,obj in samples(s,"main"):
            images={a:draw(f,T,K,d.shape)[1] for a,f in maps.items()}
            for radius in (3,7):
                t=targets(ctx[1][radius],obj)
                if not len(t.pivots):
                    continue
                ix,h=support(t,T,K,k,poses,z)
                # First qualifying reference direction. Never choose by prediction.
                rows=np.flatnonzero(h[:,2])
                first=rows[np.unique(t.centers[rows],return_index=True)[1]]
                truth=t.reference[first]
                for a in ARMS:
                    values=truth if a=="reference" else images[a].ravel()[ix[first]].astype("d")
                    ok=valid(values).all(1)
                    band=ok&(np.abs(values-truth)<=.10).all(1)
                    margin=np.minimum(values[:,0],values[:,2])-values[:,1]
                    tracks[radius,a].append(np.stack([ok,band,margin],1))
    output=[]
    for (radius,a),samples0 in tracks.items():
        ok,band,gap=np.concatenate(samples0).T
        assert len(gap)==(1214 if radius==3 else 5870)
        for step in range(-5,31):
            above=gap>step*.01+1.e-7
            output.append(dict(radius=radius,arm=a,cm=step,n=len(gap),valid=int(ok.sum()),
              band=int(band.sum()),separated=int((above*ok).sum()),
              correct=int((above*band).sum()),median_cm=float(np.median(gap[ok>0])*100)))
    save("profiles",output)


def plot():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    rows=read(ROOT/"results/profiles.csv")
    fig,axes=plt.subplots(1,2,figsize=(11.8,5.35),facecolor="white")
    fig.subplots_adjust(left=.074,right=.974,top=.715,bottom=.264,wspace=.19)
    fig.text(.043,.918,"Where does the foreground disappear?",fontsize=19,weight="bold",color="#132e44")
    fig.text(.043,.851,"Real object profiles with all three depths verified in one writing camera within 3 cm",fontsize=11,color="#426077")
    labels=["Reference","Initial map","Protected edits","Two confirmations","Centre confirmation only"]
    colors=["#8e9dad","#284362","#9762a9","#008770","#d16a27"]
    for ax,radius,n in zip(axes,(3,7),(1214,5870)):
        for j,a in enumerate(ARMS):
            rec=[q for q in rows if q["arm"]==a and q["radius"]==str(radius)]
            x=[int(q["cm"])for q in rec]
            y=[100*int(q["correct"])/n for q in rec]
            ax.plot(x,y,color=colors[j],lw=2.1 if j!=3 else 3,ls="--"if j in (0,2)else "-",label=labels[j])
        ax.set_title(f"{radius} px offset     /     {n:,} centres",fontsize=12,color="#132e44",loc="left",pad=9)
        ax.set(xlim=(-5,25),ylim=(-2,103),xticks=[-5,0,5,10,15,20,25])
        ax.axvline(10,lw=1,ls=":",color="#426077")
        ax.text(10.65,43,"10 cm test",color="#426077",fontsize=9)
        ax.grid(axis="y",lw=.6,color="#dbe4ea")
        ax.spines[["top","right","left"]].set_visible(False)
        ax.spines["bottom"].set_color("#c9d6de")
        ax.tick_params(colors="#426077",length=0,pad=6)
        ax.set_xlabel("Required gap on both sides (cm)",color="#264159",labelpad=7)
    axes[0].set_ylabel("Three depths correct and gap met (%)",color="#264159",labelpad=7)
    handles,names=axes[0].get_legend_handles_labels()
    fig.legend(handles,names,loc="lower center",bbox_to_anchor=(.5,.085),frameon=False,ncol=5,fontsize=10)
    fig.text(.043,.042,"One fixed direction per centre. Missing readings count as failures. Direct initialization, seed 11. Diagnostic subset only.",color="#486278",fontsize=9.2)
    fig.savefig(ROOT/"results/profiles.png",dpi=126)


if __name__=="__main__":
    os.umask(0o077)
    collect()
    plot()
