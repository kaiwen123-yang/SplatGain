"""Bounded TUM sensor decoding from wall-clock releases. No pre-decoding future frames."""
from concurrent.futures import ThreadPoolExecutor
from collections import deque
from time import sleep
import json
import cv2
import numpy as np

from .stream import SensorFrame, read_frames
from .v3.tum import role


def decode(root, line):
    data=json.loads(line)
    if set(data)!={'id','timestamp','K','rgb','depth','depth_scale'} or data['depth_scale']!=5000:
        raise ValueError('only the sensor packet of the registered TUM stream is accepted')
    def image(key,flag):
        path=(root/data[key]).resolve()
        if not path.is_relative_to(root.resolve()):
            raise ValueError('outside sensor root')
        return cv2.imread(str(path),flag)
    bgr=image('rgb',cv2.IMREAD_COLOR)
    z=image('depth',cv2.IMREAD_UNCHANGED)
    if bgr is None or z is None or z.dtype!=np.uint16 or bgr.shape!=(480,640,3) or z.shape!=(480,640):
        raise ValueError('invalid TUM sensor input')
    return SensorFrame(data['id'],data['timestamp'],np.array(data['K'],float),
                       cv2.cvtColor(bgr,cv2.COLOR_BGR2RGB).astype('f')/255., z.astype('f')/5000.)


def packets(root, seq, stride, now, release, pipeline):
    def read(i):
        due=release(i)
        if due is not None:
            sleep(max(0.,(due-now())/1000))
        else:
            due=now()
        start=now()
        line=seq[i][2]
        f=None
        if i%stride==0:
            f=decode(root,line) if pipeline else next(read_frames([line],root))
        return i,f,due,start,now()
    stream=(i for i in range(len(seq)) if role(i,40)=='sensor')
    if not pipeline:
        for i in stream:
            yield read(i)
        return
    jobs=deque()
    with ThreadPoolExecutor(max_workers=1) as worker:
        for i in stream:
            jobs.append(worker.submit(read,i))
            if len(jobs)==3:
                yield jobs.popleft().result()
        while jobs:
            yield jobs.popleft().result()
