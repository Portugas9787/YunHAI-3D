"""Build the ORB landmark bank from multiple registered reference views."""
from pathlib import Path
import time

import cv2
import numpy as np
import pycolmap as pc

from tracker.orb_landmarks import extract, orb_extractor, pair_indices


def project(xyz,view):
    pc=xyz@view["R"].T+view["t"]
    with np.errstate(invalid="ignore",divide="ignore"):
        return pc[:,:2]/pc[:,2:3],pc[:,2]


def triangulate(view,jview,ii,jj):
    X=np.full((len(view["xy"]),3),np.nan)
    target=np.full((len(X),2),np.nan)
    angle=np.zeros(len(X))
    if not len(ii):
        return X,target,angle
    yi=view["uv"][ii]
    yj=jview["uv"][jj]
    hom=cv2.triangulatePoints(view["P"],jview["P"],yi.T,yj.T)
    with np.errstate(invalid="ignore",divide="ignore"):
        pts=(hom[:3]/hom[3]).T
    p1,z1=project(pts,view)
    p2,z2=project(pts,jview)
    a=pts-view["c"]; b=pts-jview["c"]
    cosine=(a*b).sum(axis=1)/(np.linalg.norm(a,axis=1)*np.linalg.norm(b,axis=1)+1e-12)
    ang=np.degrees(np.arccos(np.clip(cosine,-1,1)))
    err1=np.linalg.norm((yi-p1)*view["focals"],axis=1)
    err2=np.linalg.norm((yj-p2)*jview["focals"],axis=1)
    ok=(z1>0)&(z2>0)&(ang>1.2)&(ang<65)&(err1<2.5)&(err2<2.5)
    X[ii[ok]]=pts[ok]
    target[ii[ok]]=yj[ok]
    angle[ii[ok]]=ang[ok]
    return X,target,angle


def build(model,images,bank,*,source_frames=None, source_by_name=None):
    start=time.perf_counter()
    cv2.setNumThreads(2)
    rec=pc.Reconstruction(model)
    views=[]
    source_by_name = source_by_name or {}
    detector=orb_extractor()
    for camera in rec.cameras.values():
        if camera.model_name not in ("SIMPLE_PINHOLE","PINHOLE"):
            raise ValueError(f"Expected a calibrated pinhole reference, got {camera.model_name}")
    if source_frames is None:
        ims=sorted(rec.images.values(),key=lambda im:im.name)
    else:
        ims=sorted((im for im in rec.images.values() if im.has_pose and im.name in source_frames),
                   key=lambda im:(source_by_name.get(im.name, ""), source_frames[im.name]))
        if not ims:
            raise ValueError("This recording has no registered reference images")
    # Keep the construction reproducible and the online index bounded on slow reference walks.
    selected=[]
    def frame_id(im):
        if source_frames is not None:
            return source_frames[im.name]
        return int("".join(c for c in Path(im.name).stem if c.isdigit()))
    for i, im in enumerate(ims):
        group = source_by_name.get(im.name)
        first = i == 0 or source_by_name.get(ims[i-1].name) != group
        last = i == len(ims)-1 or source_by_name.get(ims[i+1].name) != group
        if first or last or frame_id(im)-frame_id(selected[-1])>=5:
            selected.append(im)
    for im in selected:
        camera=rec.cameras[im.camera_id]
        k=camera.calibration_matrix()
        gray=cv2.imdecode(np.fromfile(images/im.name,dtype=np.uint8),cv2.IMREAD_GRAYSCALE)
        if gray is None or gray.shape!=(camera.height,camera.width):
            raise ValueError(f"Reference image dimensions differ from its camera: {im.name}")
        xy,desc,key=extract(gray,detector)
        pose=im.cam_from_world()
        v=dict(name=im.name,frame=frame_id(im),R=pose.rotation.matrix(),t=pose.translation,
               c=im.projection_center(),P=pose.matrix(),xy=xy,desc=desc,key=key,
               camera_id=im.camera_id,K=k,focals=np.diag(k)[:2],
               uv=(xy-k[:2,2])/np.diag(k)[:2])
        direct=np.full((len(xy),3),np.nan)
        idx=im.get_observation_point2D_idxs()
        if len(idx) and len(xy):
            pix=np.stack([im.point2D(i).xy for i in idx])
            index=cv2.flann_Index(pix.astype(np.float32),dict(algorithm=1,trees=2))
            close,squared=index.knnSearch(xy.astype(np.float32),1,params=dict(checks=18))
            d,near=np.sqrt(squared[:,0]),close[:,0]
            for j in np.flatnonzero(d<2):
                point=rec.point3D(im.point2D(idx[near[j]]).point3D_id)
                if point.track.length()>=3 and point.error<2.:
                    direct[j]=point.xyz
        v["direct"]=direct
        views.append(v)
    print("Reference views",len(views),"extracted",round(time.perf_counter()-start,1),flush=True)
    numbers=np.array([v["frame"] for v in views], dtype=np.int64)
    groups={}
    for i, view in enumerate(views):
        groups.setdefault(source_by_name.get(view["name"]), []).append(i)
    groups={key:np.array(indices) for key, indices in groups.items()}
    # The runtime uses frame distance to diversify retrieval. Separate recordings
    # by a gap so equal frame numbers from different videos remain eligible.
    retrieval_numbers=numbers.copy()
    next_base=0
    for indices in groups.values():
        retrieval_numbers[indices]+=next_base
        next_base=int(retrieval_numbers[indices].max())+64
    sizes=[]; descriptors=[]; anchors=[]; direct_count=0; multiview_count=0
    cached={}
    for i,v in enumerate(views):
        if i%25==0: print("Landmarks",i,round(time.perf_counter()-start,1),flush=True)
        same=groups[source_by_name.get(v["name"])]
        neighbors=sorted({int(same[np.argmin(abs(numbers[same]-(v["frame"]+offset)))])
                          for offset in (-38,-20,-9,9,20,38)}-{i})
        Xs=[]; targets=[]; angles=[]
        for j in neighbors:
            key=(min(i,j),max(i,j))
            if key not in cached:
                cached[key]=pair_indices(views[key[0]]["desc"],views[key[1]]["desc"],.8)
            ids=cached[key] if i==key[0] else cached[key][::-1]
            x,y,a=triangulate(v,views[j],*ids)
            Xs.append(x); targets.append(y); angles.append(a)
        out=v["direct"].copy()
        high_score=np.full(len(out),-1.)
        for h,x in enumerate(Xs):
            support=np.zeros(len(out),int)
            for j,target in zip(neighbors,targets):
                uv,z=project(x,views[j])
                support+=(z>0)&(np.linalg.norm((uv-target)*views[j]["focals"],axis=1)<3.2)
            # At least two neighbors support the same point in addition to its reference view.
            score=support*100+np.minimum(angles[h],50)
            better=(support>=2)&(score>high_score)
            out[better]=x[better];high_score[better]=score[better]
        okay=np.isfinite(out).all(axis=1)
        direct_count+=int((okay&(high_score<0)).sum())
        multiview_count+=int((high_score>=0).sum())
        anchors.append(out[okay].astype(np.float32));descriptors.append(v["desc"][okay]);sizes.append(okay.sum())
    bank.parent.mkdir(parents=True,exist_ok=True)
    np.savez(bank,xyz=np.concatenate(anchors),desc=np.concatenate(descriptors),
             offsets=np.r_[0,np.cumsum(sizes)],keys=np.stack([v["key"] for v in views]),
             frames=retrieval_numbers,K=views[0]["K"],shape=[camera.height,camera.width],
             camera_ids=np.array([v["camera_id"] for v in views]),
             reference_K=np.stack([v["K"] for v in views]))
    print("Bank:",len(views),"views",multiview_count,"native ORB tri-view observations,",
          direct_count,"close SfM observations;",round(time.perf_counter()-start,1),"s",flush=True)
