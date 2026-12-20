"""Paired geometry, photograph and source corrections, with one row per held traversal."""
from argparse import ArgumentParser
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import numpy as np
from experiments.v3j_protocol import queries
from experiments.v3i_wins import wins
from experiments.v3h_render import decode
from experiments.v3e_measure import read
from experiments.v3e_paired import support,save
from experiments.v3j_score import read as scores


def measure(root,ref,arms,compare):
    output=[]
    for n in (1,2,3):
        base=root/str(n)/'vis'
        rows={a:scores(base/a) for a in arms}
        combos=[(a,b) for a in arms for b in compare if a!=b]
        if any([v['index'] for v in r]!=queries(n) for r in rows.values()):
            raise ValueError('unpaired frames')
        def one(k):
            valid,truth,edge=support(read(ref/f'{k}.depth',(480,640),'<u2'))
            z={a:decode(base/a,k)[1][valid] for a in arms}
            e={a:np.abs(zz-truth) for a,zz in z.items()}
            good={a:(e[a]<=.10)&(z[a]>0) for a in arms}
            ans=[]
            for a,b in combos:
                common=(z[a]>0)&(z[b]>0)
                fixed=good[a]&~good[b]
                harmed=~good[a]&good[b]
                ans.append([len(truth),common.sum(),e[a][common].sum(),e[b][common].sum(),
                            fixed.sum(),harmed.sum(),(fixed&edge).sum(),(harmed&edge).sum()])
            return np.asarray(ans)
        with ThreadPoolExecutor(3) as pool:
            totals=sum(pool.map(one,queries(n)))
        for (a,b),numbers in zip(combos,totals,strict=True):
            den,m,x,y,f,h,ef,eh=numbers
            if (f-h!=sum(r['ok10'] for r in rows[a])-sum(r['ok10'] for r in rows[b]) or
                    ef-eh!=sum(r['edge10'] for r in rows[a])-sum(r['edge10'] for r in rows[b])):
                raise ValueError('wrong pairing')
            result=wins(rows[a],rows[b])
            output.append(dict(fold=n,arm=a,reference=b,valid=int(den),common=int(m),common_cm=100*x/m,
                control_cm=100*y/m,corrected=int(f),broken=int(h),net_pp=100*(f-h)/den,
                edge_fixed=int(ef),edge_harmed=int(eh),**result))
        print(n,'paired',len(combos),flush=True)
    return output


if __name__=='__main__':
    p=ArgumentParser(description=__doc__)
    for k in ('root','ref','out'):
        p.add_argument(k,type=Path)
    p.add_argument('arms',nargs='+')
    p.add_argument('--controls',nargs='+',required=True)
    a=p.parse_args()
    save(a.out,measure(a.root,a.ref,a.arms,a.controls))
