"""Directional RGB/depth edge offsets. This is a registration diagnostic, not a metric calibration."""
import sys
from experiments.v7_cr_common import (inputs,init,save,collect,torch,np,gpu,TARGET,decompress,image)

OFFSETS=tuple(range(-10,11))


def accumulate(stats,role,z,c):
    for axis in ("u","v"):
        d=z if axis=="u"else z.transpose(1,2)
        rgb=c if axis=="u"else c.transpose(1,2)
        # A 15 cm depth step with measured, internally flat three-sample sides.
        p=d[...,12:-13]
        q=d[...,13:-12]
        valid=(p>0)&(q>0)&((p-q).abs()>=.15)
        for k in (1,2):
            valid&=((d[...,12-k:-13-k]-p).abs()<=.05)&((d[...,13+k:-12+k]-q).abs()<=.05)
        j,y,x=torch.where(valid)
        x+=12
        w,h=d.size(2),d.size(1)
        radial=((x+.5-w/2)/(w/2))**2+((y-h/2)/(h/2))**2
        offset=torch.tensor(OFFSETS,device=d.device)
        steps=x[:,None]+offset[None]
        value=rgb[j[:,None],y[:,None],steps]
        other=rgb[j[:,None],y[:,None],steps+1]
        diff=(other-value).abs().mean(2)
        # Each edge contributes total weight one to the normalized profile when nonconstant.
        profile=diff/diff.sum(1,keepdims=True).clamp_min(1.e-6)
        for part,mask in (("all",x>=0),("center",radial<=.5),("rim",radial>.5)):
            key=role,axis,part
            item=torch.stack([mask.sum().expand(len(OFFSETS)),(diff*mask[:,None]).sum(0,dtype=torch.double),
                              (profile*mask[:,None]).sum(0,dtype=torch.double)])
            stats[key]=stats.get(key,0)+item


@torch.inference_mode()
def measure(n):
    init()
    r,c,z,*_=inputs(n)
    stats={}
    for i in range(0,len(c),6):
        accumulate(stats,"writes",gpu(z[i:i+6])/5000.,gpu(c[i:i+6]))
    ids=r["order"]
    for i in range(0,len(ids),6):
        block=ids[i:i+6]
        depth=gpu(np.stack([image(j)for j in block]))*.001
        color=gpu(np.stack([np.frombuffer(decompress((TARGET/str(j)).read_bytes()),np.uint8)
                            .reshape(480,640,3)for j in block]))
        accumulate(stats,"query",depth,color)
    rows=[]
    for (role,axis,part),v in stats.items():
        for delta,(m,diff,value)in zip(OFFSETS,v.T.tolist(),strict=True):
            rows.append(dict(fold=n,role=role,axis=axis,band=part,offset=delta,edges=int(m),
                             gradient=diff,weight=value))
    save("cr_edges_"+str(n),rows)


if __name__=="__main__":
    if sys.argv[1:]:
        measure(int(sys.argv[1]))
    else:
        collect("cr_edges","v7_cr_edges",["cr_edges"])
