"""Report opportunities rejected by the calibrated gate separately from candidate ranking errors."""
from pathlib import Path
import numpy as np
from experiments.v3h_stream_report import read,publish
from experiments.v3h_render import digest
from experiments.v3u_forks import DATA,PUB
from splatgain.v3u_learn import ARMS,SEEDS
def check():
    logs=[]
    for start,root,methods in [('v3t',DATA,ARMS),('same_random',DATA.parent/'cold',('joint','pool'))]:
        for k in SEEDS:
            history=[]
            for arm in methods:
                folder=root/f'fit/{arm}_{k}'
                rec,=read(folder/'receipt.csv')
                assert rec['folds']==digest(folder/'calibration.npz')
                with np.load(folder/'calibration.npz') as z:
                    pred,scope,decision,outcome=[z[v].astype('d') for v in ('oof','order','selected','actual')]
                assert (np.bincount(scope.astype('i'))==96).all() and pred.shape==outcome.shape==(288,8)
                assert np.isfinite(pred).all() and not pred[:,0].any() and not outcome[:,0].any()
                # Every proposal in this measured bank is legal, including partial and structural alternatives.
                best=1+pred[:,1:].argmax(1)
                idx=np.arange(len(best))
                propose=pred[idx,best]
                actual=outcome[idx,best]
                passed=propose>float(rec['threshold'])
                alt=np.where(passed,best,0)
                assert np.array_equal(alt,decision)
                accepted=outcome[idx,alt]
                assert abs(float(rec['fit_cross_value'])-accepted.mean())<1.e-6
                opportunity=outcome.max(1)
                ranking=opportunity-actual.clip(0)
                gate=actual.clip(0)-accepted
                assert (ranking>=0).all() and (gate>=0).all()
                assert np.allclose(ranking+gate+accepted,opportunity)
                history.append(rec['parent'])
                logs.append(dict(init=start,arm=arm,seed=k,threshold=rec['threshold'],prefixes=len(best),
                   possible=int((opportunity>0).sum()),proposed_good=int((actual>0).sum()),activated=int(passed.sum()),
                   fixed=int((accepted>0).sum()),harmed=int((accepted<0).sum()),gate_rejected_good=int((~passed&(actual>0)).sum()),
                   gate_stopped_harm=int((~passed&(actual<0)).sum()),upper=opportunity.mean(),rank_cost=ranking.mean(),
                   gate_cost=gate.mean(),net=accepted.mean()))
            if start=='same_random':assert len(set(history))==1
    publish(PUB,'within_train',logs)
    for v in logs:
        if v['arm'] in ('pool','joint'):print(*(v[k] for k in ('init','arm','seed','activated','fixed','harmed','net')))
if __name__=='__main__':check()
