"""Cache only the causal solve inputs for counterfactual replay."""
import os,sys
from pathlib import Path
import cv2,torch
from experiments.v3p_protocol import DATA,sequence,read,get,atomic,publish,PUB,SCENES
from splatgain.v3p_rays import packet


def run():
    torch.set_num_threads(1)
    cv2.setNumThreads(1)
    s,part=sys.argv[1].rsplit('_',1)
    seq=sequence(s)[1]
    rows=read(DATA/f'output/prefix_{s}.csv')
    records=[]
    for a in rows[int(part)::2]:
        i=int(a['index'])
        m,r=get(s,i,a['role'])
        f=packet(m,r,seq[r['later'][0]])
        q=f.inputs
        packed_data=dict(inputs=q,values=f.values,axes=f.axes,restore=f.restore)
        atomic(packed_data,DATA/f'prefix/{s}/{i}.ray')
        g=q['moment']
        assert g.shape==(102,6,10,10) and float((g-g.transpose(2,3)).abs().max())<1.e-4
        assert torch.allclose(g[:,:4,7],torch.zeros_like(g[:,:4,7]))
        records.append(dict(scene=s,index=i,role=a['role'],pose=int(q['allow']),undo=int(q['legal'][:,3].sum()),
                    child=int((g[:,4:,7,7]>1e-7).sum()),old=int((g[:,:,6,6]>1e-7).sum()),count=len(g)))
    publish(DATA/'output','ray_'+sys.argv[1],records)
    print(s,part,len(records),flush=True)


def collect():
    rows=[r for s in SCENES for i in range(2) for r in read(DATA/f'output/ray_{s}_{i}.csv')]
    assert len(rows)==len({(r['scene'],r['index']) for r in rows})==344
    publish(PUB,'ray_support',rows)
    print([sum(int(r[k]) for r in rows) for k in ['pose','undo','old','child']])


if __name__=='__main__':
    if sys.argv[1]=='collect':collect()
    else:run()
