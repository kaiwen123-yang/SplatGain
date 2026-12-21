"""Validate coverage, shared camera clocks, full factorial arms and public media independently."""
import json,csv,subprocess,os
from pathlib import Path
from PIL import Image
from experiments.v3h_stream_report import read,publish
from experiments.v3h_render import digest
from experiments.v3j_protocol import keep,queries

P=Path(__file__).resolve().parents[1]/'results/v3r'


def records(name,count):
    rows=read(P/(name+'.csv'))
    assert len(rows)==count,(name,count,len(rows))
    return rows


def close():
    for path in sorted(P.glob('*.csv')):
        with path.open() as f:
            src=csv.reader(f)
            header=next(src)
            assert len(header)==len(set(header))
            for row in src:
                assert len(row)==len(header) and not any(x.lower() in ('inf','-inf','nan') for x in row),path
    scores=records('tum',364)
    costs=records('cost',301)
    seals=records('seals',301)
    fields=records('fields',195)
    corridor=records('corridor',260)
    cover=records('coverage',7)
    for f,n in dict(references=75,prefixes=56,horizons=7952,matched=994,primary=16,
            loop_blocks=536,gate_choices=15,loop=12,gate=3,decisions=60,depth=364,
            revision=3,all_graph=1,all_gofusion=1,localization=3,gofusion=3,external=16,
            review=12,review_budget=9,interventions=44,control=76,by_scene=140,macro=40,decomposition=112,storage=379).items():
        records(f,n)
    for name in ['effects','effects_folds','effects_h4','effects_h8']:
        for r in read(P/(name+'.csv')):
            delta=sum(float(r[t]) for t in ('location_review','same_cost_action','precision'))
            assert abs(delta-float(r['change']))<1.e-8
    macro={(r['split'],r['arm']):r for r in read(P/'macro.csv')}
    for v in read(P/'primary.csv'):
        assert macro[v['split'],v['arm']]==v
    rows=[]
    for s in sorted(set(r['scene'] for r in scores)):
        v=[r for r in scores if r['scene']==s]
        z=[r for r in seals if r['scene']==s]
        budget=[r for r in costs if r['scene']==s]
        assert len(v)==52 and len(z)==len(budget)==43
        assert len({r['queries'] for r in z})==1
        assert len({(r['writes'],r['windows'],r['retained'],r['rolled'],r['tail_writes']) for r in budget})==1
        assert all(int(r['tail_writes'])==64 and int(r['retained'])==int(r['mature'])+64 for r in budget)
        assert len({(r['planned'],r['views'],r['missing'],r['sensors']) for r in v})==1
        m=v[0]
        rows.append(dict(kind='TUM',sequence=s,inputs=m['sensors'],planned=m['planned'],missing=m['missing'],
                   views_per_condition=m['views'],conditions=len(v),image_scores=len(v)*int(m['views']),
                   new_fields=len(z),distinct_new=len({r['map_sha'] for r in z})))
    assert len(rows)==7 and sum(int(r['planned']) for r in rows)==305 and sum(int(r['missing']) for r in rows)==18
    for n in [1,2,3,'all']:
        items=[r for r in fields+cover if r['fold']==str(n)]
        new=[r for r in items if r['build']=='P1']
        assert len({(r['K'],r['inputs'],r['gsplat'],r['valid'],r['missing']) for r in items})==1
        assert len({r['track'] for r in new})==1
        assert len({r['arm'] for r in new})==(7 if n=='all' else 25)
        assert len(items)==(7 if n=='all' else 65)
        assert len({r['cameras'] for r in items})==(1 if n=='all' else 4)
        view=1158 if n=='all' else len(queries(n))
        assert all(int(r['views'])==view and int(r['writes'])==len(keep(n)) for r in items)
        assert all(int(r['points'])+int(r['extra_points'])<=1250000 for r in items if r['arm'].startswith('limit_'))
        rows.append(dict(kind='same_route' if n=='all' else 'whole_lap_held',sequence=n,inputs=len(keep(n)),
            planned=view,missing=items[0]['missing'],views_per_condition=view,conditions=len(items),
            image_scores=view*len(items),new_fields=len(set(r['arm'] for r in new)),distinct_new=len(set(r['model'] for r in new))))
    for n in (1,2,3):
        q=[r for r in read(P/'review_budget.csv') if int(r['fold'])==n]
        assert len(q)==3 and len({(r['selected_from'],float(r['writes']),float(r['retained']),float(r['offered_negative'])) for r in q})==1
        assert int(float(q[0]['retained']))==48*len(keep(n))//3
        m=next(t for t in rows if t['sequence']==n)
        rows.append(dict(m,kind='review_only',conditions=2,image_scores=2*len(queries(n)),new_fields=2,
                        distinct_new=len({x['map_sha'] for x in q if x['arm']!='native'})))
    publish(P,'receipt',rows)
    video=P/'comparison.mp4'
    probe=json.loads(subprocess.check_output(['ffprobe','-v','error','-select_streams','v:0','-show_entries',
                      'stream=codec_name,pix_fmt,width,height,r_frame_rate,nb_frames,duration','-of','json',video]))
    data,=probe['streams']
    assert (int(data['nb_frames']),data['codec_name'],data['pix_fmt'],data['r_frame_rate'])==(3543,'h264','yuv420p','12/1')
    assert (data['width'],data['height'])==(1600,944) and abs(float(data['duration'])-295.25)<.001
    table=P/'comparison.png'
    with Image.open(table) as im:
        w,h=im.size
        assert w==2512 and h>5500
        im.verify()
    report=[dict(name=video.name,sha=digest(video),bytes=video.stat().st_size,width=1600,height=944,
                 frames=3543,seconds=295.25),
            dict(name=table.name,sha=digest(table),bytes=table.stat().st_size,width=w,height=h,frames=1,seconds='')]
    publish(P,'media',report)
    for r in report:print(r)
    for k in ('TUM','whole_lap_held','same_route','review_only'):
        print(k,*[sum(int(r[col]) for r in rows if r['kind']==k) for col in ('new_fields','distinct_new','image_scores')])


if __name__=='__main__':close()
