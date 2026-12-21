"""Post-hoc error transfer by reference edge. Reconstruct each valid bit position, no model tuning."""
from pathlib import Path
from statistics import mean
import sys,os,numpy as np
from experiments.v3l_score import query_list,measured
from experiments.v3s_forks import PUB,DATA,read,publish,TRAIN,SCENES
from splatgain.v3s_learn import SEEDS

def run(scene):
    clock=[(i,q) for i,q in query_list(scene) if q.pose is not None]
    rows=[]
    for seed in SEEDS:
        bank={}
        for a in ('relation','anchor','pool','plain','local','ttt'):
            base=DATA if a!='ttt' else Path(os.environ['VR'])/'run'
            d=base/f'scores/{scene}/{a}_{0 if a=="anchor" else seed}'
            bank[a]=dict(pix=np.fromfile(d/'correct.bin','u1'),pos=0,rows=read(d/'per_view.csv'))
        for t,(i,q) in enumerate(clock):
            _,z,edge=measured(q)
            n=len(z)
            end=(n+7)//8
            masks={}
            for a,v in bank.items():
                r=v['rows'][t]
                assert int(r['index'])==i and n==int(r['valid']) and int(edge.sum())==int(r['edge'])
                ok=np.unpackbits(v['pix'][v['pos']:v['pos']+end],count=n).astype(bool)
                v['pos']+=end
                assert int(ok.sum())==int(r['ok10']) and int(ok[edge].sum())==int(r['edge10'])
                masks[a]=ok
            y=masks.pop('relation')
            for name,x in masks.items():
                for region,ids in (('edge',edge),('interior',~edge)):
                    plus=int((y&~x&ids).sum())
                    minus=int((x&~y&ids).sum())
                    rows.append(dict(scene=scene,seed=seed,index=i,control=name,region=region,valid=int(ids.sum()),
                                     fixed=plus,damaged=minus,net=plus-minus))
        for v in bank.values():assert v['pos']==len(v['pix']) and len(v['rows'])==len(clock)
    publish(DATA/'output','edges_'+scene,rows)
    print(scene,len(rows),flush=True)

def collect():
    rows=sum([read(DATA/'output'/f'edges_{s}.csv') for s in SCENES],[])
    assert len(rows)==287*3*5*2
    by=[]
    for s in SCENES:
        for k in SEEDS:
            for control in ('anchor','pool','plain','local','ttt'):
                hits=[r for r in rows if r['scene']==s and int(r['seed'])==k and r['control']==control]
                groups=[]
                for region in ('edge','interior'):
                    z=[r for r in hits if r['region']==region]
                    valid,up,down=(sum(int(v[q]) for v in z) for q in ('valid','fixed','damaged'))
                    groups.append((region,valid,up,down))
                n=sum(t[1] for t in groups)
                for region,valid,up,down in groups:
                    by.append(dict(scene=s,seed=k,control=control,region=region,valid=valid,total=n,
                                   fixed=up,damaged=down,pixel_pct=100*valid/n,
                                   fixed_pct=100*up/valid,damaged_pct=100*down/valid,
                                   net_pp=100*(up-down)/valid,whole_pp=100*(up-down)/n))
    macros=[]
    for split in ('dev','training'):
        for c in ('anchor','pool','plain','local','ttt'):
            for area in ('edge','interior'):
                matches=[t for t in by if t['control']==c and t['region']==area and
                    ((t['scene'] in TRAIN)==(split=='training'))]
                d=dict(split=split,control=c,region=area,
                    **{k:mean(r[k] for r in matches) for k in ('pixel_pct','fixed_pct','damaged_pct','net_pp','whole_pp')},
                    pairs=len(matches),wins=sum(r['net_pp']>0 for r in matches))
                macros.append(d)
    paired=read(PUB/'paired.csv')
    for v in macros[::2]:
        ctrl='ddd' if v['control']=='anchor' else v['control']
        def value(key):
            row,=[p for p in paired if p['arm']=='relation' and p['split']==v['split'] and p['control']==ctrl and p['metric']==key]
            return float(row['improvement'])
        total=sum(u['whole_pp'] for u in macros if u['split']==v['split'] and u['control']==v['control'])
        assert abs(total-value('ok10_pct'))<1.e-7
        assert abs(v['net_pp']-value('edge10_pct'))<1.e-7
    publish(PUB,'edge_scenes',by)
    publish(PUB,'edge_summary',macros)
    for v in macros:
        if v['control'] in ('pool','anchor'):print(v)

if __name__=='__main__':
    if sys.argv[1]=='collect':collect()
    else:run(sys.argv[1])
