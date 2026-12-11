"""Localize against an optional, map-derived SIFT landmark index."""
import hashlib

import cv2
import numpy as np
import pycolmap as p

from .pose_estimation import estimate, match
from phone_pair_tools.supplemental_cache import supplemental_trees


class SupplementalMatcher:
    def __init__(self,path,map_dir,camera):
        expected=hashlib.sha256((map_dir/'frozen.json').read_bytes()).hexdigest()
        with np.load(path,allow_pickle=False) as data:
            if str(data['frozen_sha256'].item())!=expected:
                raise ValueError("补充定位索引与所选地图的指纹不一致")
            xyz=np.asarray(data['xyz'],np.float64)
            self.desc=np.ascontiguousarray(data['desc'],dtype=np.float32)
            if self.desc.shape!=(len(xyz),128) or xyz.shape[1:]!=(3,) or len(xyz)<18:
                raise ValueError("补充定位索引的坐标或描述子无效")
            # The bank contains measured reference descriptors and world points.
            # Its reference lenses need not equal this independent query lens.
            # One landmark may have different descriptors among its reference views.
            ids=data['landmark_ids'] if 'landmark_ids' in data else xyz
            _,first,self.landmarks=np.unique(ids,return_index=True,return_inverse=True,axis=0)
            self.landmarks=self.landmarks.ravel()
            self.xyz=xyz[first]
            self.ref_ids=np.asarray(data["ref_ids"],int) if "ref_ids" in data else None
        self.camera=camera
        self.flann=supplemental_trees(map_dir,self.desc)
        self.views={}
        opt=p.FeatureExtractionOptions()
        opt.num_threads=1
        opt.sift.first_octave=-1
        opt.sift.max_num_features=4000
        self.sift=p.Sift(opt,p.Device.cpu)

    def locate(self,gray):
        kp,desc=self.sift.extract(np.ascontiguousarray(gray))
        if len(kp)<18:
            return np.empty((0,5))
        qd=np.ascontiguousarray(desc*512,dtype=np.float32)
        indices,d=self.flann.knnSearch(qd,8,params=dict(checks=64))
        labels=self.landmarks[indices]
        different=labels!=labels[:,:1]
        runner=d[np.arange(len(d)),different.argmax(axis=1)]
        accepted=np.flatnonzero(different.any(axis=1)&(d[:,0]<.82**2*runner))
        pairs=[(int(q),int(labels[q,0]),float(d[q,0])) for q in accepted]
        res=estimate(pairs,kp[:,:2],self.xyz,self.camera,split_check=True)
        if not res["valid"] and self.ref_ids is not None:
            # A few views of a rare direction can be outvoted by common corridor
            # views. Repeat the ratio test within the strongest candidate images.
            votes=np.bincount(self.ref_ids[indices[accepted,0]],minlength=self.ref_ids.max()+1)
            for view in np.argsort(-votes)[:5]:
                if votes[view]<3:break
                if view not in self.views:
                    ii=np.flatnonzero(self.ref_ids==view)
                    if len(ii)<8:continue
                    self.views[view]=(ii,cv2.flann_Index(self.desc[ii],dict(algorithm=1,trees=2)))
                ii,index=self.views[view]
                pairs.extend((q,int(self.landmarks[ii[j]]),d) for q,j,d in match(index,qd,.80))
            res=estimate(pairs,kp[:,:2],self.xyz,self.camera,split_check=True)
        if not res['valid']:
            return np.empty((0,5))
        good=res['_in_pairs']
        return np.column_stack((kp[good[:,0],:2],self.xyz[good[:,1]]))
