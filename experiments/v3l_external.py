"""Run the frozen external binary at exactly the TUM map sensor resolution."""
from pathlib import Path
import csv,hashlib,json,os,subprocess,re,resource
from argparse import ArgumentParser
import cv2
import numpy as np
from scipy.spatial.transform import Rotation
from splatgain.v3.tum import pairs,role
from experiments.v3h_stream_report import publish,read
from experiments.v3h_render import digest

SCENES=('1_desk','1_desk2','1_room','1_xyz','2_desk','2_xyz','3_long_office_household')
BINARY='438c3622c2a9027d7eddeb2e20b90cbe898039611ae49a1832cf7c1ca2d1218f'


def stage(data,env,scene,folder):
    raw=data/'data'/('rgbd_dataset_freiburg'+scene)
    cameras=data/'tracks'/(scene+'.csv')
    timeline=read(cameras)
    frames=pairs(raw)[0]
    valid={int(r['index']):r for r in timeline if r['T_wc'] and int(r['index'])%8==0}
    if not valid or any(role(k,40)!='sensor' for k in valid):raise ValueError('invalid role')
    d=folder/'mav0'
    for key in ('rgb0','depth0','cam0','cam1'):(d/key/'data').mkdir(parents=True,exist_ok=True)
    names=[];poses=[]
    check=hashlib.sha256()
    for k,v in valid.items():
        t,tz,line=frames[k]
        x=json.loads(line)
        if (t,tz)!=(float(v['rgb_time']),float(v['depth_time'])):raise ValueError('bad clock')
        rgb=cv2.imread(str(raw/x['rgb']),1)[1::4,1::4].copy()
        z=cv2.imread(str(raw/x['depth']),-1)[1::4,1::4].copy()
        if z.dtype!=np.uint16 or z.shape!=(120,160) or rgb.shape!=(120,160,3):raise ValueError('bad input')
        ns=int(round(t*1.e9))
        name=f'{k:06}.png'
        colour=d/'rgb0/data'/name
        if not colour.exists():
            if not cv2.imwrite(str(colour),rgb) or not cv2.imwrite(str(d/'depth0/data'/name),z):raise IOError(name)
            for tag in ('cam0','cam1'):os.link(colour,d/tag/'data'/name)
        if not np.array_equal(rgb,cv2.imread(str(colour))) or not np.array_equal(z,cv2.imread(str(d/'depth0/data'/name),-1)):
            raise ValueError('sensor mismatch')
        check.update(rgb[:,:,::-1].tobytes()+z.astype('<u2').tobytes())
        T=np.asarray(json.loads(v['T_wc']))
        names.append([ns,name])
        poses.append([ns,*T[:3,3],*Rotation.from_matrix(T[:3,:3]).as_quat()])
    for k in ['cam0','cam1','depth0','rgb0','pose']:
        with (d/('gt_trajectory.csv' if k=='pose' else k+'/data.csv')).open('w',newline='') as f:
            w=csv.writer(f,lineterminator='\n')
            w.writerow('timestamp px py pz qx qy qz qw'.split() if k=='pose' else ['#timestamp [ns]','filename'])
            w.writerows(poses if k=='pose' else names)
    cfg=folder/'config';cfg.mkdir(exist_ok=True)
    for name in ('okvis2.yaml','se2.yaml','optimization_params_tum_rgbd_gs.json'):
        txt=(env/'config'/name).read_text()
        if name.endswith('yaml'):
            for src,dst in [('[640, 480]','[160, 120]'),('width: 640','width: 160'),('height: 480','height: 120'),('462.8503723144531','131.25'),('462.8101806640625','131.25'),
                            ('324.31158447265625','79.625'),('238.92179871','59.625')]:
                txt=txt.replace(src,dst)
            txt=txt.replace('238.9217987060547','59.625')
            for key in ['scale','depth_scaling_factor']:
                txt=re.sub('(?m)^(\\s*'+key+':) 0.001\\s*$','\\g<1> 0.0002',txt)
            if name=='okvis2.yaml':
                txt=txt.replace('detection_threshold: 46.0','detection_threshold: 8.0')
                for line in ('focal_length: [131.25, 131.25]','principal_point: [79.625, 59.625]',
                             'image_dimension: [160, 120]'):
                    if txt.count(line)!=3 or txt.count('detection_threshold: 8.0')!=1:raise ValueError('camera mismatch: '+line)
            else:
                for field,want in dict(width=160,height=120,fx=131.25,fy=131.25,cx=79.625,cy=59.625,
                                       scale=.0002,depth_scaling_factor=.0002).items():
                    vals=re.findall(r'(?m)^\s*'+field+r': ([0-9.]+)\s*$',txt)
                    if list(map(float,vals))!=[want]:raise ValueError('invalid '+field)
        (cfg/name).write_text(txt)
    return names,dict(scene=scene,planned=len(frames[::8]),writes=len(valid),skipped=len(frames[::8])-len(valid),
                       track=digest(cameras),sensor=check.hexdigest(),width=160,height=120,detection=8,config=digest(cfg/'okvis2.yaml'),mapping=digest(cfg/'se2.yaml'))


def run(data,env,scene):
    resource.setrlimit(resource.RLIMIT_CORE,(0,0))
    folder=data/'external'/scene
    app=env/'equal/okvis2x_app_synchronous'
    if digest(app)!=BINARY:raise ValueError('wrong baseline binary')
    names,meta=stage(data,env,scene,folder)
    dst=folder/'goRun'
    if (folder/'verified.csv').exists():
        if any(read(folder/'verified.csv')[0][k]!=str(v) for k,v in meta.items()):raise ValueError('changed inputs')
        return
    dst.mkdir()
    root=env.resolve()
    import site
    lib=Path(site.getsitepackages()[0])
    paths=[root/'portable',root/'lib',Path('/usr/local/cuda/lib64'),lib/'torch/lib',lib/'nvidia/cudnn/lib',
           lib/'nvidia/cusparselt/lib',lib/'nvidia/nccl/lib']
    process_env=dict(os.environ,LD_LIBRARY_PATH=':'.join(map(str,paths))+':'+os.environ.get('LD_LIBRARY_PATH',''),
                  OMP_NUM_THREADS='2',GLOG_logtostderr='1',OPENCV_LOG_LEVEL='ERROR')
    with (dst/'run.log').open('xb') as f:
        subprocess.run([app,'--gt-poses','--headless',folder/'config/okvis2.yaml',folder/'config/se2.yaml',
                        folder/'mav0',dst],env=process_env,cwd=dst,stdout=f,stderr=subprocess.STDOUT,check=True)
    buf=(dst/'run.log').read_text(errors='replace')
    stamps=[(int(i),int(j)) for i,j in re.findall('SG8 RETURN ([0-9]+) ([0-9]+)',buf)]
    if stamps!=[(i,i) for i,_ in names] or 'GS integration failed' in buf or 'Processing complete.' not in buf:
        raise ValueError((len(stamps),len(names),'unverified integration'))
    result,=read(next(dst.glob('*run_summary.csv')))
    ply=dst/f'gs/merged/iteration_{len(names)}/point_cloud.ply'
    meta.update(keyframes=int(result['keyframes']),points=int(result['final_global_gaussian_count']),
          sha=digest(ply),binary=BINARY,global20=int('20/20' in buf))
    if not meta['global20']:raise ValueError('incomplete final optimisation')
    publish(folder,'verified',[meta])
    print('verified',meta,flush=True)


if __name__=='__main__':
    a=ArgumentParser(description=__doc__)
    a.add_argument('scene',choices=SCENES)
    a.add_argument('--data',type=Path,default=Path(os.environ['DATA']))
    a.add_argument('--env',type=Path,default=Path(os.environ['GOENV']))
    cv2.setNumThreads(1)
    run(**vars(a.parse_args()))
