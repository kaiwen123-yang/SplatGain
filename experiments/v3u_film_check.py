"""Validate all public reference panels and immutable masks before inserting the v3u panels."""
from experiments.v3u_film import (np,torch,cv2,os,DATA,SCENES,TUM,prepared,query_list,render,
    Path,VS,VT,COR,foldqueries,publish,PUB)
from experiments.v3l_score import measured

@torch.inference_mode()
def run():
    os.chdir(DATA)
    cv2.setNumThreads(1)
    torch.set_num_threads(1)
    out=[]
    for s in SCENES:
        qs=dict(query_list(s))
        for a in ('snet','tnet','ddd','go'):
            d,model,rows=prepared(s,a)
            correct=0;valid=0
            for i,q in qs.items():
                if q.pose is None:
                    assert i not in rows
                    continue
                r,bits=rows[i]
                if model is None:
                    with np.load(d/f'{i}.npz') as o:z=o['z']
                else:_,z=render(model,q)
                mask,depth,_=measured(q)
                ok=(z[mask]>0)&(abs(z[mask]-depth)<=.1)
                assert np.array_equal(np.packbits(ok),bits)
                correct+=int(ok.sum())
                valid+=len(ok)
            out.append(dict(scene=s,arm=a,planned=len(qs),views=len(rows),valid=valid,correct=correct))
        print(s,len(qs),len(rows),flush=True)
    for n in (1,2,3):
        order=foldqueries(n)
        for d in (VS/f'boards/{n}/relation/scores',VT/f'boards/{n}/selective/scores',
                  COR/f'score/{n}/P1/ddd/X1',COR/f'score/{n}/P1/go/X1',COR/f'score/{n}/P1/limit_ddd/X1'):
            with np.load(d/'grid.npz') as z:assert np.array_equal(z['ids'],order)
    assert sum(r['views'] for r in out)==287*4
    publish(PUB,'panel_check',out)
if __name__=='__main__':run()
