"""Diagnostic: warp a smoothed, spatially completed disparity for the current frame only."""
import cv2
import numpy as np
from splatgain.v3.tum import K


def extend(d):
    known=d>0
    if not known.any():
        raise ValueError('no range')
    _,labels=cv2.distanceTransformWithLabels((~known).astype('uint8'),cv2.DIST_L2,5,
                                             labelType=cv2.DIST_LABEL_PIXEL)
    lut=np.zeros(int(labels.max())+1,'f')
    lut[labels[known]]=d[known]
    return lut[labels]


def dense_right(gray,z,baseline=.075,*,fx=K[0,0],depth_scale=5000.):
    """depth_scale is the number of stored depth units in one metre."""
    if (not np.isfinite([baseline,fx,depth_scale]).all()
            or min(baseline,fx,depth_scale)<=0 or gray.shape!=z.shape or z.ndim!=2):
        raise ValueError('invalid registered stereo adapter input')
    h,w=z.shape
    # No previous image, pose prediction or global map enters this operation.
    coarse=cv2.resize(z,(w//2,h//2),interpolation=cv2.INTER_NEAREST)
    disparity=np.float32(fx*baseline*depth_scale)/np.maximum(1,extend(coarse))
    d=cv2.resize(cv2.medianBlur(disparity,5),(w,h),interpolation=cv2.INTER_LINEAR)
    x=np.arange(w,dtype='f')[None,:]
    y=np.broadcast_to(np.arange(h,dtype='f')[:,None],(h,w))
    # Scatter disparity to the rectified coordinates and fill small occlusion gaps.
    dst=np.rint(x-d).astype('i')
    ok=dst>=0
    vis=np.zeros((h,w),'f')
    np.maximum.at(vis,(y[ok].astype('i'),dst[ok]),d[ok])
    # A disoccluded point behind the foreground prefers the farther surface.
    holes=vis==0
    near=cv2.dilate(vis,np.ones((1,7),'uint8'))
    vis[holes]=near[holes]
    vis=extend(vis)
    return cv2.remap(gray,x+cv2.medianBlur(vis,3),y,cv2.INTER_LINEAR,borderMode=cv2.BORDER_REPLICATE)
