"""Match one live RGB frame to indexed ORB landmarks."""
import cv2
import numpy as np

from .navigation_assets import read_bank_arrays


WORK_WIDTH = 800


def orb_extractor():
    return cv2.ORB_create(nfeatures=1800, scaleFactor=1.2, nlevels=7, edgeThreshold=20,
                          patchSize=31, fastThreshold=12)


def image_key(gray):
    thumb = cv2.resize(gray,(48,32),interpolation=cv2.INTER_AREA).astype(np.float32)
    appearance = thumb-thumb.mean()
    gx=cv2.Sobel(thumb,cv2.CV_32F,1,0)
    gy=cv2.Sobel(thumb,cv2.CV_32F,0,1)
    parts = [appearance]
    for a in (gx,gy):
        parts.append(cv2.resize(np.abs(a),(24,16),interpolation=cv2.INTER_AREA))
    normalized=[p.ravel()/(np.linalg.norm(p)+1e-6) for p in parts]
    return np.concatenate(normalized)


def extract(gray, extractor):
    scale = WORK_WIDTH/gray.shape[1]
    h = round(gray.shape[0]*scale)
    small = cv2.resize(gray,(WORK_WIDTH,h),interpolation=cv2.INTER_AREA)
    kp,desc = extractor.detectAndCompute(small,None)
    xy = np.array([k.pt for k in kp],dtype=np.float32).reshape(-1,2)
    xy=(xy+.5)/[scale,h/gray.shape[0]]
    if desc is None:
        desc=np.empty((0,32),np.uint8)
    return xy,desc,image_key(small)


def pair_indices(left,right,ratio):
    if len(left)<2 or len(right)<2:
        return np.empty(0,int),np.empty(0,int)
    pairs=cv2.BFMatcher(cv2.NORM_HAMMING).knnMatch(left,right,k=2)
    good=[m for m,n in pairs if m.distance<ratio*n.distance and m.distance<74]
    good.sort(key=lambda m:m.distance)
    if not good:
        return np.empty(0,int),np.empty(0,int)
    ids=np.array([(m.queryIdx,m.trainIdx) for m in good],np.int32)
    _,first=np.unique(ids[:,1],return_index=True)
    return ids[first,0],ids[first,1]


class AnchorMatcher:
    def __init__(self,bank,*,camera=None):
        for name, array in read_bank_arrays(bank).items():
            setattr(self, name, array)
        if camera is None and len(np.unique(getattr(self,"camera_ids",[1])))>1:
            raise ValueError("A multi-camera ORB bank requires an explicit query camera")
        if camera is not None:
            self.K=camera.calibration_matrix()
        self.extractor=orb_extractor()

    def locate(self,gray):
        xy,desc,key=extract(gray,self.extractor)
        best=np.empty((0,5),np.float64)
        # Retrieve by current image content only. No route timetable is used.
        similarities=np.einsum("ij,j->i",self.keys,key)
        candidates=[]
        for i in np.argsort(-similarities):
            if all(abs(self.frames[i]-self.frames[j])>=8 for j in candidates):
                candidates.append(i)
                if len(candidates)==12:
                    break
        if len(desc)<17:
            return best
        index=cv2.flann_Index(desc,dict(algorithm=6,table_number=8,key_size=14,multi_probe_level=1))
        for order,i in enumerate(candidates):
            a,b=self.offsets[i:i+2]
            ref_desc=self.desc[a:b]
            if len(ref_desc)<17:
                continue
            nearest,dist=index.knnSearch(ref_desc,2,params={})
            # LSH may return only one binary descriptor from a probed bucket.
            # Require a real runner-up before applying the ratio test.
            complete=((nearest>=0)&(nearest<len(desc))&(dist>=0)&(dist<=256)).all(axis=1)
            mi=np.flatnonzero(complete&(nearest[:,0]!=nearest[:,1])&(dist[:,0]<.77*dist[:,1])&(dist[:,0]<65))
            mi=mi[np.argsort(dist[mi,0])]
            qi,take=np.unique(nearest[mi,0],return_index=True)
            mi=mi[take]
            if len(qi)<17 and order==0:
                qi,mi=pair_indices(desc,ref_desc,.80)
            if len(qi)<17:
                continue
            uv=xy[qi]
            X=self.xyz[a+mi].astype(np.float64)
            ok,rvec,tvec,inliers=cv2.solvePnPRansac(X,uv,self.K,None,iterationsCount=250,
                            reprojectionError=3.8,confidence=.997,flags=cv2.SOLVEPNP_EPNP)
            if not ok or inliers is None or len(inliers)<17:
                continue
            keep=inliers.ravel();X=X[keep];uv=uv[keep]
            rvec,tvec=cv2.solvePnPRefineLM(X,uv,self.K,None,rvec,tvec)
            reproj=cv2.projectPoints(X,rvec,tvec,self.K,None)[0].reshape(-1,2)
            rot=cv2.Rodrigues(rvec)[0]
            keep=(np.linalg.norm(reproj-uv,axis=1)<3.8)&((X@rot.T+tvec.ravel())[:,2]>0)
            X=X[keep];uv=uv[keep]
            if len(X)<=max(16,len(best)):
                continue
            area=cv2.contourArea(cv2.convexHull(uv.astype(np.float32)))/gray.size
            cells=np.floor(uv/[gray.shape[1]/4,gray.shape[0]/4]).astype(int)
            if area<.04 or len(np.unique(cells,axis=0))<5:
                continue
            best=np.column_stack([uv,X])
            if len(best)>=65:
                break
        return best
