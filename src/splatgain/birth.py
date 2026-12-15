"""Physical edits of disjoint cohorts. All pixels and IDs refer to the input map."""
import numpy as np

MENU = ("keep","tangent","normal","rotate","opacity","soft","wide")
CONTROLS = (*MENU,"center","add","joint")
COUNT = 48


def pixels(points, view):
    p = (points-view.pose[:3,3])@view.pose[:3,:3]
    q = p@view.K.T
    x,y = np.rint(q[:,:2]/np.maximum(q[:,2:],.05)).astype(np.int64).T
    h,w = view.size
    ok = (p[:,2]>.05)&(x>=0)&(y>=0)&(x<w)&(y<h)
    return x.clip(0,w-1),y.clip(0,h-1),p[:,2],ok


def regions(field, start, camera):
    x,y,z,ok = pixels(field["center"],camera)
    if camera.size!=(120,160) or not 0<=start<=len(x):
        raise ValueError("expected the registered 160 by 120 grid and a valid birth index")
    ok[:start] = False
    return np.where(ok,y//20*8+x//20,-1)


def assignment(region, actions):
    if (actions.shape!=(COUNT,) or not np.issubdtype(actions.dtype,np.integer)
            or actions.min()<0 or actions.max()>=len(MENU) or region.min()<-1 or region.max()>=COUNT):
        raise ValueError("unknown action or region")
    return np.r_[actions,0][region]


def apply(field, code, anchor):
    """Anchor is the latest camera. Optional per-point basis freezes past edits."""
    if code.shape!=(len(field["ids"]),) or not np.isin(code,np.arange(len(MENU))).all():
        raise ValueError("one legal edit is required per ID")
    out = dict(field)
    s = out["log_scale"] = field["log_scale"].copy()
    s[(code==1)|(code==5),:2] += np.log(.8)
    s[code==2,2] += np.log(.5)
    s[code==6,:2] += np.log(1.25)
    if (code==3).any():
        R = out["orientation"] = field["orientation"].copy()
        R[code==3] = anchor if anchor.ndim==2 else anchor[code==3]
    o = out["opacity_logit"] = field["opacity_logit"].copy()
    active = (code==4)|(code==5)
    alpha = .8/(1+np.exp(-o[active]))
    o[active] = np.log(alpha/(1-alpha))
    return out


def controls(field, region, f, old_depth):
    """Freeze the same birth cohort. Only 'add' is allowed to change cardinality."""
    base = np.where(region>=0,1,0)
    out = {key:apply(field,base*i,f.pose[:3,:3]) if i else field for i,key in enumerate(MENU)}
    x,y,z,ok = pixels(field["center"],f)
    depth = f.depth[y,x]
    use = ok & (region>=0) & (depth>=.12)&(depth<=8.) & (np.abs(depth-z)<=.1)
    shift = np.clip(depth[use]-z[use],-.02,.02)
    center = field["center"].copy()
    center[use] += (center[use]-f.pose[:3,3])*(shift/z[use])[:,None]
    out["center"] = dict(field,center=center)
    out["joint"] = dict(out["soft"],center=center)
    # Extra samples only at a miss or a measured surface in front of the prediction.
    eligible = ((old_depth==0)|(old_depth>f.depth+.1)) & (f.depth>=.12)&(f.depth<=8.)
    ids = np.flatnonzero(eligible)
    ids = ids[((np.arange(768)+.5)*len(ids)/768).astype(int)] if len(ids)>768 else ids
    y,x = np.unravel_index(ids,f.size)
    z = f.depth[y,x]
    local = np.column_stack((x,y,np.ones(len(x))))@np.linalg.inv(f.K).T*z[:,None]
    n = len(field["ids"])
    extra = dict(ids=np.arange(n,n+len(ids)),center=local@f.pose[:3,:3].T+f.pose[:3,3],
        orientation=np.broadcast_to(f.pose[:3,:3],(len(ids),3,3)),
        log_scale=np.log(.62*z[:,None]*[1.,1.,.18]/np.sqrt(f.K[0,0]*f.K[1,1])),
        opacity_logit=np.full(len(ids),np.log(4.)),rgb=f.rgb[y,x])
    out["add"] = {k:np.concatenate((a,extra[k].astype(a.dtype))) for k,a in field.items()}
    return out


def witnesses(view, anchor):
    """Map each valid measured point onto the grid of the decision camera."""
    y,x = np.nonzero((view.depth>=.12)&(view.depth<=8.))
    z = view.depth[y,x]
    local = np.column_stack((x,y,np.ones(len(z))))@np.linalg.inv(view.K).T*z[:,None]
    xx,yy,_,ok = pixels(local@view.pose[:3,:3].T+view.pose[:3,3],anchor)
    return y[ok],x[ok],yy[ok]//20*8+xx[ok]//20


def statistics(view,anchor,weights,depths):
    """Region proxy, not the exact causal contribution of one isolated tile."""
    y,x,region = witnesses(view,anchor)
    z = view.depth[y,x].astype(float)
    w = weights[y,x].astype(float)
    def count(a):
        return np.bincount(region,weights=np.broadcast_to(a,z.shape),minlength=COUNT)
    def read(k):
        d = depths[k][y,x]
        missed = d<=0
        near = (d<z-.1)&~missed
        good = np.abs(d-z)<=.1
        return good,near,missed
    good,near,miss = read("keep")
    context = np.column_stack([count(1),count(w),count(good),count(near),count(miss),count(z)])
    outcomes = []
    for k in MENU[1:]:
        g,a,m = read(k)
        win,loss = ~good&g,good&~g
        outcomes.append(np.column_stack([count(win),count(loss),count(win*w),count(loss*w),
            count(near&~a),count(a&~near),count(miss&~m),count(m&~miss)]))
    return context,np.stack(outcomes,1)
