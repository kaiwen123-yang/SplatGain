"""Read sensor-only IMU samples and restore non-query RGB-D for independent odometry."""
from pathlib import Path
from argparse import ArgumentParser
from zipfile import ZipFile
import csv,json,struct
from hashlib import sha256
from concurrent.futures import ThreadPoolExecutor
import numpy as np
import cv2
from experiments.v3h_inputs import encode
from experiments.v3j_protocol import lap


def stamp(data):
    a,b=struct.unpack_from('<II',data,4)
    return a*10**9+b


def inertial(b):
    n=struct.unpack_from('<I',b,12)[0]
    off=4+((12+n+7)//8)*8
    if b[16:16+n].rstrip(b'\0')!=b'camera_accel_gyro_optical_frame' or len(b)!=off+296:
        raise ValueError('wrong IMU schema')
    return (stamp(b),*struct.unpack_from('<3d',b,off+104),*struct.unpack_from('<3d',b,off+200))


def restore(bag,sensors,original,calibration,out):
    from mcap.reader import NonSeekingReader
    cv2.setNumThreads(1)
    out.mkdir(exist_ok=True,parents=True)
    folder=out/'dense'
    folder.mkdir(exist_ok=True)
    rows=list(csv.DictReader((sensors/'list.csv').open()))
    if sha256((sensors/'list.csv').read_bytes()).hexdigest()!=(original/'sealed').read_text().strip():
        raise ValueError('sensor history changed')
    K=np.load(sensors/'K.npy')
    meta=json.loads(calibration.read_text())
    info=meta['cam']['/camera/color/camera_info']
    if not np.array_equal(K,np.reshape(info[0],(3,3))):
        raise ValueError('calibration mismatch')
    lut=cv2.initUndistortRectifyMap(K,np.array(info[1]),None,K,(640,480),cv2.CV_16SC2)
    (out/'tf.json').write_text(json.dumps(meta['tf']))
    wanted={}
    for r in rows:
        i=int(r['id'])
        if not lap(i) or i%8==4 or int(r['map']):
            continue
        for kind,k in (('color','t'),('depth','d')):
            wanted[kind,int(r[k])]=i,r['sha']
    imu=[]
    partial={}
    pending=[]
    with ThreadPoolExecutor(5) as pool,ZipFile(bag) as z:
        for name in sorted(f for f in z.namelist() if f.endswith('.mcap')):
            with z.open(name) as f:
                for _,channel,m in NonSeekingReader(f,validate_crcs=True).iter_messages(log_time_order=False):
                    if channel.topic=='/camera/gyro_accel/sample':
                        imu.append(inertial(m.data))
                        continue
                    if channel.topic not in ('/camera/color/image_raw','/camera/depth/image_raw'):
                        continue
                    k=channel.topic.split('/')[2]
                    key=k,stamp(m.data)
                    if key not in wanted:
                        continue
                    i,d=wanted.pop(key)
                    packet=partial.setdefault(i,{})
                    packet[k]=m.data[72:]
                    if len(packet)==2:
                        pending.append(pool.submit(encode,i,packet['color'],packet['depth'],K,lut,d,folder))
                        del partial[i]
                        if len(pending)>=12:
                            pending.pop(0).result()
            print(len(imu),len(wanted),flush=True)
    for t in pending:t.result()
    if wanted or partial:raise ValueError('missing sensor input')
    ns=np.array([v[0] for v in imu],dtype='i8')
    x=np.array([v[1:] for v in imu])
    if not np.isfinite(x).all():raise ValueError('IMU not finite')
    order=np.argsort(ns,kind='stable')
    t,u=np.unique(ns[order],return_index=True)
    np.savez(out/'imu.npz',ns=t,gyro=x[order[u],:3],acc=x[order[u],3:])
    result=dict(imu=len(imu),unique=len(t),frames=len(list(folder.iterdir())),
                reversed=int((np.diff(ns)<0).sum()),max_gap_ms=float(np.diff(t).max()*1.e-6))
    print(result,np.percentile(np.linalg.norm(x[:,3:],axis=1),[1,50,99]))
    (out/'sensor.json').write_text(json.dumps(result))


if __name__=='__main__':
    p=ArgumentParser(description=__doc__)
    for k in ('bag','sensors','original','calibration','out'):
        p.add_argument(k,type=Path)
    restore(**vars(p.parse_args()))
