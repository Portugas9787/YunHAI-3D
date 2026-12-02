"""Use a coarse current camera pose to search existing map observations."""
import cv2
import numpy as np


def components(row):
    c, f, u = [np.array([row[k+a] for a in "xyz"]) for k in "cfu"]
    return c, np.stack((np.cross(f,u),-u,f))


def rotated_hint(previous,gray,hint,K):
    """Estimate a relative rotation from current RGB measurements, without translation."""
    if hint is None or previous is None:
        return None
    xy=cv2.goodFeaturesToTrack(previous,150,.009,7)
    if xy is None or len(xy)<28:
        return None
    opts=dict(winSize=(19,19),maxLevel=3)
    uv,ok,_=cv2.calcOpticalFlowPyrLK(previous,gray,xy,None,**opts)
    back,back_ok,_=cv2.calcOpticalFlowPyrLK(gray,previous,uv,None,**opts)
    good=ok.ravel().astype(bool)&back_ok.ravel().astype(bool)&(np.linalg.norm(back-xy,axis=2).ravel()<.9)
    if good.sum()<28:
        return None
    x,y=xy[good,0],uv[good,0]
    H,m=cv2.findHomography(x,y,cv2.RANSAC,1.5,maxIters=800)
    if H is None or m is None or m.sum()<max(24, .45*len(x)):
        return None
    def rays(p):
        v=np.column_stack(((p-K[:2,2])/K.diagonal()[:2],np.ones(len(p))))
        return v / np.linalg.norm(v,axis=1)[:,None]
    keep=m.ravel().astype(bool)
    support=y[keep].astype(np.float32)
    h,w=gray.shape
    cells=np.clip((support/[w,h]*4).astype(int),0,3)
    if (len(np.unique(cells[:,0]+4*cells[:,1]))<6 or
            cv2.contourArea(cv2.convexHull(support))/(w*h)<.12):
        return None
    a,b=rays(x[keep]),rays(y[keep])
    u,_,v=np.linalg.svd(b.T@a)
    ray_fit=u@np.diag([1,1,np.linalg.det(u@v)])@v
    _,rotations,_,_=cv2.decomposeHomographyMat(H,K)
    rotations=[r for r in rotations if np.isfinite(r).all()]
    if not rotations:
        return None
    step=min(rotations,key=lambda r:np.linalg.norm(r-ray_fit))
    if np.linalg.norm(cv2.Rodrigues(step)[0])>np.deg2rad(20):
        return None
    residual=np.degrees(np.arccos(np.clip(((a@step.T)*b).sum(1),-1,1)))
    median,p90=np.percentile(residual,[50,90])
    if median>.7 or p90>1.75:
        return None
    _,old=components(hint)
    updated=step@old
    return {**hint,**{k+a:v for k,vec in (("f",updated[2]),("u",-updated[1])) for a,v in zip("xyz",vec)},
            "rotation_inliers":int(len(support)),"rotation_median_deg":float(median)}
