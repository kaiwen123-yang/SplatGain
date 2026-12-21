"""A single three-lap map for coverage. It never contributes a held-lap score."""
import os,sys,json,cv2
from itertools import combinations
from pathlib import Path
import numpy as np
from experiments.v3r_paths import ROOT,OLD,COR,PUB,LINK,surface
from experiments.v3j_protocol import LAPS,lap,keep,queries,digest,verify
from experiments.v3k_graph import Lap,links,bridge,optimise,pivot,measured_edge,query_cameras
from experiments.v3k_export import fold
from experiments.v3h_stream_report import publish,read
from experiments.v3j_go_remote import main as runner

D=ROOT/'all'
W=COR/'maps/all'
B=Path(os.environ['BASE'])/'go'


def graph(axes):
    # One joint graph. Initialize both later traversals in the first frame.
    def links_for(a,b):
        return [(i,j,T,w) for i,j,T,w in links(LINK,a.n,b.n) if i in a.valid and j in b.valid]
    for b in axes[1:]:
        a=axes[0]
        b.align(pivot([(a.lookup[i]@T,b.lookup[j],w) for i,j,T,w in links_for(a,b)]))
    nodes=np.concatenate([a.P for a in axes])
    ids=np.concatenate([a.knots for a in axes])
    assert len(set(ids))==len(ids)
    lookup=dict(zip(ids,range(len(nodes)),strict=True))
    edges=sum([a.chain(lookup[a.knots[0]]) for a in axes],[])
    before=[]
    obs=[]
    for a,b in combinations(axes,2):
        for i,j,M,w in links_for(a,b):
            edges.append((lookup[i],lookup[j],measured_edge(a.lookup[i],b.lookup[j],M),1))
            before.append(np.linalg.norm(np.linalg.solve(a.lookup[i]@M,b.lookup[j])[:3,3]))
            obs.append((i,j,M))
        M,info=bridge(OLD/'odom',a,b)
        if M is None:raise ValueError('missing boundary')
        edges.append((lookup[a.knots[-1]],lookup[b.knots[0]],measured_edge(a.P[-1],b.P[0],M),2))
    P,iters=optimise(nodes,edges)
    trace={}
    for a in axes:
        start=lookup[a.knots[0]]
        trace.update(zip(a.ids,a.corrected(P[start:start+len(a.P)]),strict=True))
    def discrepancy(t):return np.median([np.linalg.norm(np.linalg.solve(t[i]@M,t[j])[:3,3]) for i,j,M in obs])
    return trace,dict(iterations=iters,links=len(obs),seams=3,initial_m=np.median(before),after_m=discrepancy(trace)),discrepancy


def paths():
    D.mkdir(exist_ok=True)
    W.mkdir(exist_ok=True)
    (W/'maps').mkdir(exist_ok=True)
    (D/'frames').mkdir(exist_ok=True)
    keys=keep('all')
    assert len(keys)==3474 and not any(k%8==4 for k in keys)
    records={}
    for n in LAPS:
        src=ROOT/str(n)
        meta,rows=verify(src)
        for r in rows:
            k=int(r['id'])
            assert records.setdefault(k,r)==r
            if not (D/'frames'/str(k)).exists():os.link(src/'frames'/str(k),D/'frames'/str(k))
        if not (D/'K.npy').exists():(D/'K.npy').symlink_to(src/'K.npy')
        assert digest(D/'K.npy')==meta['intrinsics']
    rows=[records[k] for k in keys]
    publish(D,'list',rows)
    (D/'frames/sealed').write_text(digest(D/'list.csv'))
    axes=[Lap(OLD/'odom',D/'frames',np.load(D/'K.npy'),n) for n in LAPS]
    trace,counts,check=graph(axes)
    prior=np.stack([trace[i] for i in keys])
    revised,x,probe,rel=surface(D,'all',prior,rows)
    np.savez(D/'prior.npz',ids=keys,poses=prior)
    np.savez(D/'track.npz',ids=keys,poses=revised)
    publish(D,'witness',probe)
    # Apply the same anchor transform to the non-query odometry within its eight-frame block.
    corrections={i//8:S@np.linalg.inv(T) for i,T,S in zip(keys[1::3],prior[1::3],revised[1::3],strict=True)}
    corrected={i:corrections[i//8]@t for i,t in trace.items() if i//8 in corrections}
    assert np.allclose(np.stack([corrected[i] for i in keys]),revised)
    ids=sorted(sum([list(queries(n)) for n in LAPS],[]))
    valid=set.union(*(a.valid for a in axes))
    ns=np.load(Path(os.environ['LAST'])/'corridor/indoor_retry_1219/eval_ns.npy')
    V=query_cameras({k:t for k,t in corrected.items() if k in valid},ns,query=ids)
    Q=np.full((10204,4,4),np.nan)
    for k,T in V.items():Q[k]=T
    np.save(D/'queries.npy',Q)
    meta=dict(fold='all',writes=len(keys),anchors=len(keys)//3,queries=len(ids),
              inputs=digest(D/'list.csv'),poses=digest(D/'track.npz'),prior=digest(D/'prior.npz'),intrinsics=digest(D/'K.npy'))
    (D/'sealed.json').write_text(json.dumps(meta))
    verify(D)
    result=dict(**meta,**counts,accepted=len(rel),final_m=check(corrected),localized=len(V),views=digest(D/'queries.npy'))
    publish(PUB,'all_graph',[result])
    print(result,flush=True)


def ledger():
    from experiments.v3j_prior import make
    from experiments.v3j_associate import run
    from experiments.v3i_radiance import build
    from experiments.v3r_sites import run as pick,pair
    make(D,W,None,'ledger')
    if not (W/'pack/sealed.json').exists():run(D,W)
    if not (W/'maps/background.npz').exists():
        build(D/'frames',D,D/'track.npz',W/'maps/background.npz',anchors=keep('all')[1::3])
    pick('all')
    pair('all')


def go():
    from experiments.v3r_inputs import check
    check()
    fold(ROOT,B/'input',folds=['all'])
    app=json.loads((B/'input/1/go.json').read_text())['app']
    runner('all',app,B)
    src=B/'input/all'
    r=json.loads((src/'go.json').read_text())
    meta,_=verify(D)
    assert all(r[k]==meta[k] for k in ['fold','inputs','poses','writes'])
    model=src/f"goRun/gs/merged/iteration_{r['writes']}/point_cloud.ply"
    assert digest(model)==r['sha']
    (W/'GOFusion.ply').symlink_to(model)
    (W/'go.json').symlink_to(src/'go.json')
    publish(PUB,'all_gofusion',[r])


def board():
    from experiments.v3r_board import build
    build('all',arms=['joint','direct','mlp','ttt','ddd','mmm'],limited=[])


if __name__=='__main__':
    cv2.setNumThreads(1)
    dict(graph=paths,ledger=ledger,board=board,go=go)[sys.argv[1]]()
