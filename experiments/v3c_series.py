"""Audit the six remaining TUM sequences under the matched v3c protocol.

The independent benchmark processes finish before the offline readout.
No reference poses enter either mapper. Reopen and recovered variants have
separate output directories and must not silently replace a failed arm.
"""
from argparse import ArgumentParser
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from types import SimpleNamespace
import json
import time

import cv2
import numpy as np

from experiments.v3c_lens import views,frame,read_ply,to_field,Tiled,file_hash
from experiments.v3c_score import ORDER,validate,score
from experiments.v3_map_projection import bounded_field
from experiments.v3b_report import save,read
from splatgain.v3.tum import K,verify_track

# Packet count, sensor poses, mapping writes, retained reference poses, held references, origin.
PLAN={
    '1_desk':(573,559,72,573,14,0),
    '1_xyz':(792,773,99,790,19,0),
    '1_desk2':(620,451,59,612,15,0),
    '1_desk2_recovery':(620,605,78,612,15,0),
    '1_room':(1352,1319,169,1352,33,0),
    '2_xyz':(3615,3525,452,3615,90,0),
    '2_desk':(2893,2821,362,2223,54,0),
    '3_long_office_household':(2488,2426,311,2486,62,2)
}


def layout(scene,tum,tracks):
    name=scene.removesuffix('_recovery')
    root=tum/('rgbd_dataset_freiburg'+name)
    folder={'1_desk':'desk','1_xyz':'xyz','1_desk2_recovery':'recovery/1_desk2'}.get(scene,name)
    return root,tracks/folder/'C7/track.csv'


def audit(scene,root,track):
    packets,cams=views(root,track)
    poses=verify_track(packets,read(track))
    ids=[i for i in poses if i%8==0]
    valid=[i for i,c in enumerate(cams) if c is not None]
    query=list(range(39,len(packets),40))
    tested=[i for i in query if cams[i] is not None]
    origin=next(i for i in poses if cams[i] is not None)
    found=(len(packets),len(poses),len(ids),len(valid),len(tested),origin)
    if found!=PLAN[scene] or set(ids)&set(query):
        raise ValueError((scene,found))
    info=dict(scene=scene,pairs=len(packets),sensor=len(packets)-len(query),poses=len(poses),
              writes=len(ids),scheduled=len(range(0,len(packets),8)),references=len(valid),
              queries=len(query),scored=len(tested),origin=origin,track=file_hash(track),
              pose_gaps=' '.join(str(i) for i in range(0,len(packets),8) if i not in poses),
              reference_gaps=' '.join(str(i) for i in query if i not in tested))
    return info,ids,cams


def group(a):
    root,track=layout(a.scene,a.tum,a.tracks)
    info,ids,cams=audit(a.scene,root,track)
    runs=a.folder/'measured'
    folders=[runs/f'{j:02}_{m}' for j,m in enumerate(ORDER)]
    rows=[json.loads((p/'done.json').read_text()) for p in folders]
    validate(rows,info['writes'])
    receipts={}
    reference=json.loads((Path(__file__).resolve().parents[1]/'results/v3c/desk/receipt.json').read_text())['measured/01_go']
    for p,r in zip(folders,rows,strict=True):
        if r['scene']!=root.name.split('freiburg')[-1] or r['track']!=info['track'] or r['variant']!=a.folder.name:
            raise ValueError('mixed arm or pose source')
        if json.loads((p/'mav0/indices.json').read_text())!=ids:
            raise ValueError('unexpected sensor set')
        if r['method']=='go':
            rec=json.loads((p/'receipt.json').read_text())
            if (rec['integrated_ids']!=ids or rec['dropped_ids'] or rec['ply']!=r['map_sha']
                    or rec['config']!=reference['config'] or not rec['refine'] or rec['binary']!=r['binary']
                    or (a.folder.name=='equal' and rec['binary']!=reference['binary'])):
                raise ValueError('incomplete or changed outside mapper')
            receipts[p.name]=rec
    if len({tuple(sorted(r['config'].items())) for r in receipts.values()})!=1:
        raise ValueError('configuration drift')
    info.update(variant=a.folder.name,inputs=rows[0]['inputs'],
                reopened=sum(r['reopened'] for r in receipts.values()))
    return info,receipts,root,track,cams,folders


def depths(args):
    folder,cams,device=args
    meta=json.loads((folder/'done.json').read_text())
    dest=folder/'readout'
    marker=dest/'depth_checked.json'
    if marker.exists() and json.loads(marker.read_text())['sha']==meta['map_sha']:
        return
    if meta['method']=='go':
        path,=(folder/'output/gs/merged').glob('iteration_*/point_cloud.ply')
        field=to_field(read_ply(path))
    else:
        path=folder/'output/map.npz'
        with np.load(path,allow_pickle=False) as data:
            field={k:data[k] for k in ('ids','center','orientation','log_scale','opacity_logit','rgb')}
    if file_hash(path)!=meta['map_sha'] or len(field['ids'])!=meta['points']:
        raise ValueError('model identity')
    renderer=Tiled(device)
    size=(480,640)
    for i,T in cams:
        fields=bounded_field(field,K,T,size)
        for mode,data in [('bounded',fields),('raw',field)]:
            im=renderer(data,K,T,size)[0]
            z=im[...,5]
            if not np.isfinite(z).all():
                raise ValueError('nonfinite depth')
            np.save(dest/f'{i}_{mode}.npy',z)
            if mode=='bounded':
                # Use identical first-hit visibility for the normalized moment check.
                hit=z>0
                expected=np.divide(im[...,3],im[...,4],out=np.zeros_like(z),where=hit)
                if not np.array_equal(expected>0,hit):
                    raise ValueError('changed opacity support')
                np.save(dest/f'{i}_moment.npy',expected)
    marker.write_text(json.dumps(dict(sha=meta['map_sha'],views=len(cams),device=device)))
    print(folder.name,'verified depths',len(cams),flush=True)


def evaluate(a):
    info,receipts,root,track,cams,folders=group(a)
    print(info,flush=True)
    targets=[(i,cams[i]) for i in range(39,len(cams),40) if cams[i] is not None]
    if a.part in ('depth','all'):
        Tiled(a.device)
        with ProcessPoolExecutor(max_workers=a.workers) as pool:
            list(pool.map(depths,[(p,targets,a.device) for p in folders]))
    if a.part=='depth':
        return
    done=a.folder/'scores'
    if done.exists():
        if read(done/'manifest.csv')[0]['inputs']!=info['inputs']:
            raise ValueError('stale scores')
        return
    for p in folders:
        d=json.loads((p/'readout/depth_checked.json').read_text())
        if d['views']!=len(targets) or d['sha']!=json.loads((p/'done.json').read_text())['map_sha']:
            raise ValueError('stale depths')
    tmp=done.with_name('scores.'+str(time.time_ns()))
    score(SimpleNamespace(root=root,track=track,writes=info['writes'],metric_device=a.device,
                          runs=a.folder/'measured',out=tmp,modes=['bounded','raw','moment']))
    warm=json.loads((a.folder/'warm/01_go/readout/checked.json').read_text())
    if len(warm['parity'])!=3 or max(warm['parity'])>1:
        raise ValueError('missing color parity')
    info['parity']=max(warm['parity'])
    save(tmp/'manifest.csv',[info])
    (tmp/'receipts.json').write_text(json.dumps(receipts,indent=1)+'\n')
    tmp.rename(done)


def main():
    p=ArgumentParser(description=__doc__)
    p.add_argument('part',choices=['manifest','depth','score','all'])
    p.add_argument('--scene',choices=list(PLAN))
    p.add_argument('--folder',type=Path)
    p.add_argument('--tum',type=Path,required=True)
    p.add_argument('--tracks',type=Path,required=True)
    p.add_argument('--workers',type=int,default=8)
    p.add_argument('--device',choices=('cpu','cuda'),default='cuda')
    a=p.parse_args()
    cv2.setNumThreads(1)
    if a.part=='manifest':
        rows=[audit(s,*layout(s,a.tum,a.tracks))[0] for s in PLAN]
        a.folder.mkdir(exist_ok=True,parents=True)
        save(a.folder/'plan.csv',rows)
    else:
        evaluate(a)


if __name__=='__main__':
    main()
