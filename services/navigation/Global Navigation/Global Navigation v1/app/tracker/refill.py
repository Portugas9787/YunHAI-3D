"""Find fresh correspondences by tracking stored map patches into a live view."""
import cv2
import numpy as np

from .navigation_assets import read_bank_arrays


class RefillBank:
    """Use a pose only as a hypothesis. Returned measurements still require PnP."""
    def __init__(self,path,*,camera=None):
        for key, array in read_bank_arrays(path).items():
            setattr(self,key,array)
        if camera is None and len(np.unique(getattr(self,"camera_ids",[1])))>1:
            raise ValueError("A multi-camera refill bank requires an explicit query camera")
        if camera is not None:
            if self.images.shape[1:]!=(camera.height//2,camera.width//2):
                raise ValueError("Reference patches and query camera must use the same tracking canvas")
            self.K=camera.calibration_matrix()
        yy,xx=np.mgrid[-3:4,-3:4]
        self.patch_y=yy.reshape(1,-1)
        self.patch_x=xx.reshape(1,-1)
        self.flow=dict(winSize=(19,19),maxLevel=2,
                       criteria=(cv2.TERM_CRITERIA_COUNT|cv2.TERM_CRITERIA_EPS,16,.04),
                       flags=cv2.OPTFLOW_USE_INITIAL_FLOW)

    def patch(self,img,xy):
        xy=np.rint(xy).astype(np.int32)
        vals=img[xy[:,1:2]+self.patch_y,xy[:,0:1]+self.patch_x].astype(np.float32)
        return vals-vals.mean(1,keepdims=True)

    def match(self,gray,hint,multiple=False):
        empty=np.empty((0,5),np.float64)
        if hint is None:
            return empty
        C=np.array([hint["c"+k] for k in "xyz"])
        F=np.array([hint["f"+k] for k in "xyz"])
        U=np.array([hint["u"+k] for k in "xyz"])
        R=np.stack((np.cross(F,U),-U,F))
        # Wrong side of the same aisle can have a similar viewing direction.
        # Compare both centre and direction in the reference model's own units.
        cos=self.forwards@F
        travel=np.linalg.norm(self.centers-C,axis=1)/np.maximum(self.depths,1e-8)
        scores=travel+1.2*(1-cos)+.35*(1-self.ups@U)
        scores[(cos<(.52 if multiple else .83))|(travel>(1.2 if multiple else .50))|(self.counts<25)]=np.inf
        if not multiple:
            ref=int(scores.argmin())
            return self._match_reference(gray,C,R,ref) if np.isfinite(scores[ref]) else empty
        chosen=[]
        observations=[]
        for ref in np.argsort(scores):
            if not np.isfinite(scores[ref]):break
            if any(self.forwards[ref]@self.forwards[j]>.986 and
                   np.linalg.norm(self.centers[ref]-self.centers[j])<.055*self.depths[ref] for j in chosen):
                continue
            chosen.append(ref)
            points=self._match_reference(gray,C,R,ref,min_points=6)
            if len(points):observations.append(points)
            # A well-supported closest view already fills the flow pool.
            if len(points)>=50 or len(chosen)==3:break
        if not observations:return empty
        # Multiple views can describe one physical corner. Keep independent landmarks.
        hits=np.vstack(observations)
        _,unique=np.unique(hits[:,2:],axis=0,return_index=True)
        return hits[np.sort(unique)]

    def _match_reference(self,gray,C,R,ref,min_points=16):
        empty=np.empty((0,5),np.float64)
        n=self.counts[ref]
        world=self.xyz[ref,:n]
        co=(world-C)@R.T
        pred=(co[:,:2]/np.maximum(co[:,2:],1e-7))*np.array([self.K[0,0],self.K[1,1]])+self.K[:2,2]
        pred=(pred*.5-.5).astype(np.float32)
        h,w=gray.shape
        ok=(co[:,2]>0)&((pred>7)&(pred<[w-7,h-7])).all(1)
        if ok.sum()<min_points:
            return empty
        uv=self.uv[ref,:n][ok]
        world=world[ok]
        initial=pred[ok]
        a=self.images[ref]
        xy,forward,err=cv2.calcOpticalFlowPyrLK(a,gray,uv,initial.copy(),**self.flow)
        back,reverse,err_back=cv2.calcOpticalFlowPyrLK(gray,a,xy,uv.copy(),**self.flow)
        valid=(forward.ravel()!=0)&(reverse.ravel()!=0)&(err.ravel()<32)&(err_back.ravel()<32)
        valid&=(np.linalg.norm(uv-back,axis=1)<1.0)&(np.linalg.norm(xy-initial,axis=1)<32)
        valid&=((xy>6)&(xy<[w-6,h-6])).all(1)
        if valid.sum()<min_points:
            return empty
        refpatch=self.patch(a,uv[valid])
        livepatch=self.patch(gray,xy[valid])
        norms=np.linalg.norm(refpatch,axis=1)*np.linalg.norm(livepatch,axis=1)
        corr=np.sum(refpatch*livepatch,axis=1)/np.maximum(norms,1e-6)
        valid_idx=np.flatnonzero(valid)[(corr>.73)&(norms>800)]
        if len(valid_idx)<min_points:
            return empty
        return np.column_stack(((xy[valid_idx]+.5)*2,world[valid_idx])).astype(np.float64)
