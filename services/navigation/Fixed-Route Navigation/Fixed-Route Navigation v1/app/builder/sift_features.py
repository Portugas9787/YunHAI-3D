"""Aggregate COLMAP image observations into searchable SIFT map landmarks."""
import sqlite3
from contextlib import closing

import cv2
import numpy as np
import pycolmap as p


def load_map(map_dir, sparse, *, compact_refs=False):
    model = p.Reconstruction(sparse)
    labels = sorted(model.points3D)
    lookup = {label: i for i, label in enumerate(labels)}
    xyz = np.array([model.point3D(label).xyz for label in labels])
    track_desc = np.zeros((len(labels),128),np.float32)
    refs = []
    db_url = (map_dir / "database.db").resolve().as_uri() + "?mode=ro"
    with closing(sqlite3.connect(db_url, uri=True)) as db:
        for im in sorted(model.images.values(),key=lambda item:item.name):
            rows,cols,raw = db.execute(
                "SELECT rows,cols,data FROM descriptors WHERE image_id=?", (im.image_id,)).fetchone()
            feat = np.frombuffer(raw, dtype=np.uint8).reshape(rows, cols)
            kp = np.asarray(im.get_observation_point2D_idxs(),dtype=int)
            descriptors = feat[kp]
            usable = np.any(descriptors,axis=1)
            if not usable.all():
                kp = kp[usable]
                descriptors = descriptors[usable]
            ids = np.array([lookup[im.point2D(i).point3D_id] for i in kp], dtype=np.int32)
            np.add.at(track_desc,ids,descriptors)
            if len(ids)>2:
                # Byte SIFT measurements are lossless until a view actually needs a FLANN index.
                refs.append((im.name,ids,descriptors if compact_refs else descriptors.astype(np.float32,copy=False)))
    has_descriptor=np.any(track_desc,axis=1)
    remap=np.cumsum(has_descriptor)-1
    refs=[(name,remap[ids],desc) for name,ids,desc in refs]
    track_desc=np.ascontiguousarray(track_desc[has_descriptor])
    xyz=xyz[has_descriptor]
    track_desc /= np.maximum(np.linalg.norm(track_desc,axis=1,keepdims=True),1e-8)
    track_desc *= 512
    index = cv2.flann_Index(track_desc,dict(algorithm=1,trees=5))
    return model, xyz, track_desc, index, refs
