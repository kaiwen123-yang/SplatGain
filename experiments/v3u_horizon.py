"""Recheck feedback reversals on the complete set of matched initial states."""
from statistics import mean
from experiments.v3h_stream_report import read,publish
from pathlib import Path
PUB=Path(__file__).resolve().parents[1]/'results/v3u'
def collect():
    values=read(PUB/'endogenous.csv')
    data={(r['scene'],r['index'],r['arm'],int(r['h'])):r for r in values}
    assert len(data)==len(values)
    out=[]
    for split in ('dev','training'):
        offered={(r['scene'],r['index']) for r in values if r['split']==split}
        sites=sorted((s,i) for s,i in offered if (s,i,'joint',15) in data)
        for a in ('joint','pool','no_undo'):
            for h in (5,7,11,15):
                records=[data[s,i,a,h] for s,i in sites]
                reference=[data[s,i,'joint',h] for s,i in sites]
                points=[float(r['gain_pp']) for r in records]
                prev=[float(r['prior_gain_pp']) for r in records if r['prior_gain_pp']]
                same=sum(all(left[key]==right[key] for key in ('corrected','harmed','valid')) for left,right in zip(records,reference,strict=True))
                assert not prev or len(prev)==len(sites)
                out.append(dict(split=split,arm=a,h=h,n=len(sites),full_n=len(offered),
                    gain_pp=mean(points),prior_pp=mean(prev) if prev else '',same_totals_as_joint=same,
                    reversal=sum(x*y<0 for x,y in zip(points,prev)) if prev else '',
                    wins=sum(x>0 for x in points),losses=sum(x<0 for x in points),
                    changed_followup=sum(float(r['follow_differences'])>0 for r in records)))
    publish(PUB,'matched_horizon',out)
if __name__=='__main__':collect()
