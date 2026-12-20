"""Gravity and fourfold horizontal-normal cues. No assertion that either lap closes."""
import numpy as np
from scipy.ndimage import gaussian_filter1d
from scipy.spatial.transform import Rotation


def optical(tf):
    def root(name):
        if name=='camera_link':
            return np.eye(4)
        parent,matrix=tf[name]
        return root(parent)@np.asarray(matrix)
    return np.linalg.solve(root('camera_color_optical_frame'),root('camera_accel_gyro_optical_frame'))[:3,:3]


def unit(v):
    return v/np.maximum(1.e-10,np.linalg.norm(v,axis=-1,keepdims=True))


def orient(a,b):
    """Shortest rotation aligning two non-antipodal directions."""
    a,b=unit(a),unit(b)
    axis=np.cross(a,b)
    mag=np.linalg.norm(axis,axis=-1)
    theta=np.arctan2(mag,(a*b).sum(-1))
    if (theta>np.pi-.01).any():raise ValueError('ambiguous axis')
    return Rotation.from_rotvec(unit(axis)*theta[...,None]).as_matrix()


def integrate(ns,gyro,times):
    """Piecewise linear interpolation of cumulative trapezoidal increments."""
    dt=np.diff(ns)*1.e-9
    if np.any(dt<=0) or np.any(dt>.025):raise ValueError('inertial sampling gap')
    w=.5*(gyro[1:]+gyro[:-1])*dt[:,None]
    total=np.cumsum(np.vstack([np.zeros(3),w]),axis=0)
    return np.diff(np.stack([np.interp(times,ns,col) for col in total.T],axis=1),axis=0)


def timed_gravity(data,raw,C):
    times=raw['ns']
    R=raw['poses'][:,:3,:3]
    # Cut inertia to the current lap BEFORE estimating lag; do not borrow the next lap.
    mask=(data['ns']>=times[0])&(data['ns']<=times[-1])
    ns=data['ns'][mask]
    g=data['gyro'][mask]@C.T
    a=data['acc'][mask]@C.T
    delta=Rotation.from_matrix(R[:-1].transpose(0,2,1)@R[1:]).as_rotvec()
    dt=np.diff(times)*1.e-9
    def objective(lag):
        diff=integrate(ns,g,times+int(lag*1.e6))-delta
        return float(np.median(np.linalg.norm(diff[2:-2],axis=1)/dt[2:-2]))
    grid=np.arange(-20,26)
    lag=int(grid[np.argmin([objective(x) for x in grid])])
    aligned=times+lag*1000000
    imu=integrate(ns,g,aligned)
    # Interpolate the measured rotation to acceleration timestamps to avoid aliasing gait.
    k=np.searchsorted(aligned,ns).clip(1,len(times)-1)-1
    s=((ns-aligned[k])/(aligned[k+1]-aligned[k])).clip(0,1)
    body=Rotation.from_rotvec(s[:,None]*delta[k]).apply(a)
    acc=(R[k]@body[...,None])[...,0]
    smooth=gaussian_filter1d(acc,1./np.median(np.diff(ns)*1.e-9),axis=0,mode='reflect')
    up=unit(smooth[np.searchsorted(ns,aligned).clip(0,len(ns)-1)])
    leveled=orient(up,np.broadcast_to([0.,1.,0.],up.shape))@R
    # Use high-frequency inertial innovations, not an unobservable integrated DC yaw rate.
    error=(R[:-1]@(imu-delta)[...,None])[...,0]
    angular=np.cumsum(np.vstack([np.zeros(3),error]),axis=0)
    corr=angular-gaussian_filter1d(angular,4.,axis=0)
    norm=np.linalg.norm(corr,axis=1,keepdims=True)
    corr*=np.minimum(1.,.05/np.maximum(norm,1.e-10))
    fused=leveled@R.transpose(0,2,1)@Rotation.from_rotvec(.65*corr).as_matrix()@R
    return leveled,fused,dict(imu_samples=len(ns),lag_ms=lag,raw_rad_s=objective(0),
        aligned_rad_s=objective(lag),high_frequency_deg=float(np.degrees(norm.mean())))


def walls(z,K,R):
    """Fourth circular moment of vertical patches whose measured tangents are continuous."""
    import cv2
    y,x=np.mgrid[2:480:4,2:640:4]
    depth=z[y,x]
    p=np.stack([(x-K[0,2])/K[0,0],(y-K[1,2])/K[1,1],np.ones_like(x)],-1)*depth[...,None]
    def sum9(x):
        return cv2.boxFilter(x,-1,(9,9),normalize=False,borderType=cv2.BORDER_CONSTANT)
    count=sum9((depth>0).astype('d'))
    ok=(count>=45)&(depth>0)
    if not ok.any():return np.zeros(3)
    mu=sum9(p)[ok]/count[ok,None]
    second=np.stack([sum9(p*p[:,:,i:i+1])[ok] for i in range(3)],-1)/count[ok,None,None]
    eig,vec=np.linalg.eigh(second-mu[:,:,None]*mu[:,None,:])
    n=vec[:,:,0]@R.T
    valid=(abs(n[:,1])<.22)&(eig[:,0]<.075*eig[:,1])&(eig[:,1]>1.e-6)
    phi=np.arctan2(n[valid,0],n[valid,2])
    moment=np.exp(4j*phi).sum()
    return np.array([len(phi),moment.real,moment.imag])


def yaw_correction(index,summary,length):
    count,re,im=summary.T
    strength=np.hypot(re,im)
    weights=np.minimum(1.,strength/300)*(count>=80)*(strength>=.40*count)
    if np.count_nonzero(weights)<8:raise ValueError('no supported directions')
    c=(re+1j*im)/np.maximum(1.,strength)
    smooth=gaussian_filter1d(weights*c,3.,mode='nearest')
    ok=(abs(smooth)>.09)
    if ok.sum()<4:raise ValueError('no observable wall axis')
    phase=np.unwrap(np.angle(smooth[ok]))/4
    yaw=np.interp(np.arange(length),index[ok],phase)
    return yaw[0]-yaw,int(ok.sum())


def transport(poses,orientation):
    step=poses[:-1,:3,:3].transpose(0,2,1)@np.diff(poses[:,:3,3],axis=0)[...,None]
    p=poses.copy()
    p[:,:3,:3]=orientation
    p[0,:3,3]=0.
    p[1:,:3,3]=np.cumsum((orientation[:-1]@step)[...,0],axis=0)
    return p
