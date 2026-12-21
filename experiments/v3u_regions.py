"""Paired pixel outcomes. Recoveries, forfeited repairs and introduced errors use distinct masks."""
import sys,os,numpy as np
from statistics import mean
from experiments.v3l_score import query_list,measured
from experiments.v3u_forks import PUB,DATA,SCENES,TRAIN,read,publish
from experiments.v3u_report import locate,JOBS,REF,SEEDS
CONTROLS=list(dict.fromkeys(a for a,k in REF+JOBS if a not in ('anchor','joint')))
ARMS=['joint']+CONTROLS
STATIC={a for a,k in REF+JOBS if k==0}
REGIONS=('edge','interior')
def run(scene):
    os.chdir(DATA)
    clock=[(i,q) for i,q in query_list(scene) if q.pose is not None]
    masks=[];keys=[]
    for i,q in clock:
        _,z,edge=measured(q)
        n=len(z)
        masks.append(np.stack([np.packbits(edge),np.packbits(~edge)]))
        keys.append((i,n,int(edge.sum())))
    regions=np.concatenate(masks,axis=1)
    pop=np.array([i.bit_count() for i in range(256)],'u1')
    def count(x):return int(pop[x].sum())
    total=sum(u[1] for u in keys)
    assert count(regions)==total and not (regions[0]&regions[1]).any()
    pairs=[];levels=[]
    for seed in SEEDS:
        bank={}
        for a in ARMS:
            k=0 if a in STATIC else seed
            root,name=locate(a,k)
            d=root/f'scores/{scene}/{name}_{k}'
            rows=read(d/'per_view.csv')
            x=np.fromfile(d/'correct.bin','u1')
            assert x.shape==regions[0].shape
            offset=0
            for (i,n,e),v in zip(keys,rows,strict=True):
                stop=offset+(n+7)//8
                assert (i,n,e)==tuple(int(v[t]) for t in ('index','valid','edge'))
                assert count(x[offset:stop])==int(v['ok10'])
                assert count(x[offset:stop]&regions[0,offset:stop])==int(v['edge10'])
                offset=stop
            assert offset==len(x)
            bank[a]=x
        y,base=bank['joint'],bank['fusion']
        # A historical, observable-to-the-evaluator set. Never enters optimization or ranking.
        opportunity=~base&bank['snet']&~bank['tnet']
        for region,mask in zip(REGIONS,regions,strict=True):
            n=count(mask)
            prior=opportunity&mask
            known=count(prior)
            left=mask&~base
            right=mask&base
            for name,x in bank.items():
                good=count(mask&x)
                repair=count(left&x)
                harm=count(right&~x)
                assert good==count(right)+repair-harm
                restored=count(prior&x)
                levels.append(dict(scene=scene,seed=seed,arm=name,region=region,valid=n,good=good,repairs=repair,harm=harm,
                        lost_s_to_t=known,regained=restored,accuracy=100*good/n,fix_pct=100*repair/n,harm_pct=100*harm/n,
                        recovery_pct=100*restored/known if known else ''))
                if name=='joint':continue
                plus=y&~x
                minus=x&~y
                fixed=count(plus&mask)
                damaged=count(minus&mask)
                new_fix=count(left&plus)
                forfeited=count(left&minus)
                new_harm=count(right&minus)
                avoided=count(right&plus)
                assert fixed==new_fix+avoided and damaged==new_harm+forfeited
                pairs.append(dict(scene=scene,seed=seed,control=name,region=region,valid=n,total=total,fixed=fixed,damaged=damaged,
                     extra_repair=new_fix,forfeited=forfeited,extra_harm=new_harm,avoided=avoided,pixel_pct=100*n/total,
                     net_pp=100*(fixed-damaged)/n,whole_pp=100*(fixed-damaged)/total,
                     fix_delta_pp=100*(new_fix-forfeited)/n,harm_delta_pp=100*(new_harm-avoided)/n))
    publish(DATA/'output','pair_'+scene,pairs)
    publish(DATA/'output','region_'+scene,levels)
    print(scene,len(ARMS),total,flush=True)

def collect():
    paired=read(PUB/'paired.csv')
    data={};by=[]
    for field in ('pair','region'):
        raw=sum([read(DATA/f'output/{field}_{s}.csv') for s in SCENES],[])
        result=[]
        label='arm' if field=='region' else 'control'
        methods=ARMS if field=='region' else CONTROLS
        assert len(raw)==7*3*len(methods)*2
        for split in ('dev','training'):
            for name in methods:
                for zone in REGIONS:
                    q=[v for v in raw if v[label]==name and v['region']==zone and ((v['scene'] in TRAIN)==(split=='training'))]
                    assert len(q)==(9 if split=='training' else 12)
                    def avg(k):return mean(float(t[k]) for t in q)
                    row=dict(split=split,region=zone,**{label:name},pairs=len(q))
                    if field=='region':
                        row.update({k:avg(k) for k in ('accuracy','fix_pct','harm_pct')})
                        row.update(lost_s_to_t=sum(int(v['lost_s_to_t']) for v in q),regained=sum(int(v['regained']) for v in q))
                        row['recovery_micro']=100*row['regained']/max(1,row['lost_s_to_t'])
                    else:
                        row.update({k:avg(k) for k in ('pixel_pct','net_pp','whole_pp','fix_delta_pp','harm_delta_pp')})
                        row['wins']=sum(float(v['net_pp'])>0 for v in q)
                    result.append(row)
        data[field]=result
        publish(PUB,field+'_scenes',raw)
        publish(PUB,field+'_summary',result)
        if field=='pair':by=raw
    for row in data['pair'][::2]:
        c,split=row['control'],row['split']
        def value(metric):
            r,=[t for t in paired if t['split']==split and t['arm']=='joint' and t['control']==c and t['metric']==metric]
            return float(r['improvement'])
        sub=[r for r in by if ((r['scene'] in TRAIN)==(split=='training')) and r['control']==c]
        assert abs(value('edge10_pct')-row['net_pp'])<1.e-7
        for key,metric,sign in [('net_pp','ok10_pct',1),('fix_delta_pp','fix_pp',1),('harm_delta_pp','harm_pp',-1)]:
            aggregate=sum(float(r[key])*int(r['valid'])/int(r['total']) for r in sub)/row['pairs']
            assert abs(aggregate-sign*value(metric))<1.e-7,(c,key,aggregate,value(metric))
    def get(c,z,k):return next(v[k] for v in data['pair'] if v['control']==c and v['region']==z and v['split']=='dev')
    def match(c,metric):return next(v for v in paired if v['split']=='dev' and v['arm']=='joint' and v['control']==c and v['metric']==metric)
    d=dict(stable_direct=int(match('ddd','ok10_pct')['stable']),stable_mlp=int(match('pool','ok10_pct')['stable']),
           edge_vs_s=get('snet','edge','net_pp'),interior_harm_vs_s=get('snet','interior','harm_delta_pp'),
           corrections_vs_t=float(match('tnet','fix_pp')['improvement']),corrections_vs_s=float(match('snet','fix_pp')['improvement']))
    d['all_criteria']=int(d['stable_direct'] and d['stable_mlp'] and d['edge_vs_s']>=0 and
                          d['interior_harm_vs_s']<0 and d['corrections_vs_t']>0)
    publish(PUB,'verdict',[d])
    print(d)
if __name__=='__main__':
    if sys.argv[1]=='collect':collect()
    else:run(sys.argv[1])
