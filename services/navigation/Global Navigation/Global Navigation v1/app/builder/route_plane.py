import csv

import cv2
import numpy as np


import pycolmap


def unit(v):
    return v / np.linalg.norm(v)


def upright_direction(views, image_dir, focal=None, cx=None, cy=None):
    """Fit vertical from image line planes, independently of the query walk."""
    initial = unit(np.median([v["up"] for v in views], axis=0))
    normals, weights = [], []
    detector = cv2.createLineSegmentDetector()
    for v in views[::5]:
        K = v.get("K")
        if K is None:
            if focal is None or cx is None or cy is None:
                raise ValueError("Each reference view needs its own camera calibration")
            K = np.array([[focal,0,cx],[0,focal,cy],[0,0,1.]])
        fx, fy, x0, y0 = K[0,0], K[1,1], K[0,2], K[1,2]
        buf = np.fromfile(image_dir / v["name"], dtype=np.uint8)
        gray = cv2.imdecode(buf, cv2.IMREAD_GRAYSCALE)
        lines = detector.detect(cv2.resize(gray, None, fx=.5, fy=.5))[0]
        if lines is None:
            continue
        for x1,y1,x2,y2 in lines[:,0,:] * 2:
            dx, dy = x2-x1, y2-y1
            length = np.hypot(dx,dy)
            if length < 60 or abs(dx) > abs(dy)*.72:
                continue
            ray1 = [(x1+.5-x0)/fx, (y1+.5-y0)/fy, 1.]
            ray2 = [(x2+.5-x0)/fx, (y2+.5-y0)/fy, 1.]
            normals.append(v["R"].T @ unit(np.cross(ray1, ray2)))
            weights.append(min(length, 300.))
    if len(normals) < 20:
        return initial, {"method":"camera-up estimate","lines":len(normals)}
    n, w = np.stack(normals), np.array(weights)
    rng = np.random.default_rng(42)
    ia, ib = rng.integers(len(n), size=(2,2200))
    cand = np.cross(n[ia], n[ib])
    cand /= np.maximum(np.linalg.norm(cand,axis=1,keepdims=True),1e-9)
    cand = cand[(cand @ initial) > np.cos(np.deg2rad(32))]
    cand = np.vstack([initial, cand])
    limit = np.sin(np.deg2rad(2.))
    cost = (np.minimum((n @ cand.T / limit)**2, 1.)*w[:,None]).sum(axis=0)
    up = cand[np.argmin(cost)]
    for _ in range(4):
        residual = np.abs(n @ up)
        ww = w*np.maximum(0,1-(residual/limit)**2)**2
        values, vectors = np.linalg.eigh(n.T @ (ww[:,None]*n))
        up = vectors[:,0]
        if up @ initial < 0:
            up = -up
    return up, {"method":"reference image vertical lines", "lines":len(n),
                "inlier_lines":int((np.abs(n@up)<limit).sum()),
                "angle_to_camera_up_deg":float(np.degrees(np.arccos(np.clip(up@initial,-1,1))))}


def reference_plane(ref_dir, model_dir, vertical=None, route_video=None):
    rec = pycolmap.Reconstruction(model_dir)
    with (ref_dir/"frames.csv").open(encoding="utf-8-sig") as f:
        manifest = {r["name"]: r for r in csv.DictReader(f)}
    views = []

    for im in rec.images.values():
        row = manifest[im.name]
        if not im.has_pose or (route_video and row.get("source") and row["source"] != route_video):
            continue
        r = np.asarray(im.cam_from_world().rotation.matrix())
        views.append(dict(name=im.name, t=float(manifest[im.name]["time"]),
                          p=np.asarray(im.projection_center()), f=r[2], up=-r[1], R=r,
                          K=rec.cameras[im.camera_id].calibration_matrix()))
    views.sort(key=lambda v:v["t"])
    if vertical is None:
        up, diag = upright_direction(views,ref_dir/"images")
    else:
        up, diag = unit(np.array(vertical["world_up"], dtype=float)), vertical
    first = views[0]
    for view in views:
        planar_forward = view["f"] - up*(view["f"] @ up)
        if np.linalg.norm(planar_forward) > 1e-5:
            forward = unit(planar_forward)
            break
    else:
        # If the camera pointed at the floor throughout, its image right axis still sets map azimuth.
        forward = unit(np.cross(up, first["R"][0]))
    right = unit(np.cross(forward,up))
    transform = np.stack([right,forward])
    origin = first["p"]
    return views, transform, origin, diag
