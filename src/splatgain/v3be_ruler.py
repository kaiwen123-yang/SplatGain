"""A geometric audit of narrow structures, for the specified simulated scene only."""
import numpy as np

POSTS=((-0.14,.012),(.01,.023),(.14,.042))
Z=1.7
HALF=.06
OFFSET=.01
SAMPLES=81


def table(T):
    if (T.shape!=(4,4) or not np.allclose(T[:3,1],[0.,1.,0.]) or
            not np.allclose(T[1,:3],[0.,1.,0.]) or not np.isfinite(T).all()):
        raise ValueError("requires the rectified horizontal yaw experiment")
    fx,cy,cx=525.,239.5,319.5
    def world(u):
        y=(u-cx)/fx
        den=T[2,0]*y+T[2,2]
        if (den<=0.).any():
            raise ValueError("post behind camera")
        z=(Z-T[2,3])/den
        return T[0,3]+z*(T[0,0]*y+T[0,2]),z
    def project(x,y):
        coords=(np.array([x,y,Z])-T[:3,3])@T[:3,:3]
        return np.rint(coords[:2]/coords[2]*fx+[cx,cy]).astype(int)
    boundary,_=world(np.arange(641)-.5)
    middle,expected=world(np.arange(640))
    levels=np.linspace(-.38,.35,SAMPLES)
    for j,(center,width) in enumerate(POSTS):
        left,right=center-HALF,center+HALF
        weights=(np.minimum(right,boundary[1:])-np.maximum(left,boundary[:-1])).clip(min=0)*1000.
        if abs(weights.sum()-120.)>1.e-6:
            raise ValueError("incomplete 120 mm interval")
        profile=np.flatnonzero(weights>0)
        rows=np.array([project(center,y)[1] for y in levels])
        if (rows.min()<0 or rows.max()>=480 or len(set(rows))!=SAMPLES):
            raise ValueError("invalid test rows")
        sites=np.array([project(center+t,0.)[0] for t in (-width/2.-OFFSET,0.,width/2.+OFFSET)])
        if not set(sites).issubset(profile):
            raise ValueError("side witness not in aperture")
        inside=np.abs(middle[profile]-center)<=width/2.
        assert inside.any() and not inside.all()
        yield j,width,rows,sites,profile,inside,weights[profile],expected[profile]


def measure(T,z,truth,thin):
    if (z.shape!=(480,640) or z.shape!=truth.shape or thin.shape!=z.shape or thin.dtype!=bool or
            not np.isfinite(z).all() or z.min()<0. or not np.isfinite(truth).all()):
        raise ValueError("invalid panels")
    results=[]
    for j,w,rows,sites,profile,inside,weights,expected in table(T):
        zone=np.ix_(rows,profile)
        gt=truth[zone]
        pred=z[zone]
        if not np.array_equal(np.broadcast_to(inside,gt.shape),thin[zone]):
            raise ValueError("post identity disagrees with reference projection")
        on_post=(np.abs(gt-expected)<=.001)
        assert (gt[:,~inside]-expected[~inside]>.10).all()
        assert np.array_equal(on_post,thin[zone])
        side=~on_post
        ok=(pred>0.)&(abs(pred-gt)<=.1)
        front=(pred>0.)&(pred<gt-.1)
        far=pred>gt+.1
        missing=pred==0.
        assert np.all(ok.astype(int)+front+far+missing==1)
        match=(abs(pred-expected)<=.1)&(pred>0.)
        def extent(m):
            return float((m@weights).mean())
        test=np.ix_(rows,sites)
        a=z[test]
        q=truth[test]
        known=thin[test]
        assert known[:,1].all() and not known[:,[0,2]].any()
        valid=(a>0.)&(np.abs(a-q)<=.1)
        flank=valid[:,0]&valid[:,2]
        both=flank&valid[:,1]&(a[:,0]>a[:,1]+.1)&(a[:,2]>a[:,1]+.1)
        result=dict(post=j,width_mm=round(1000*w),rows=len(rows),
               true_raster_mm=extent(on_post),depth_matched_mm=extent(match),hit_on_mm=extent(ok&on_post),
               miss_on_mm=extent(missing&on_post),near_side_mm=extent(front&side),far_side_mm=extent(far&side),
               miss_side_mm=extent(missing&side),correct_side_mm=extent(ok&side),
               hit_pct=100.*extent(ok&on_post)/extent(on_post),axis=int(valid[:,1].sum()),
               both_sides=int(flank.sum()),three=int(both.sum()))
        assert abs(result["true_raster_mm"]+sum(result[k] for k in
            ("near_side_mm","far_side_mm","miss_side_mm","correct_side_mm"))-120.)<1.e-6
        results.append(result)
    return results
