"""Project the reconstructed landmarks and the primary walk onto the display plane."""
import json
import os
from functools import lru_cache
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont
from .route_plane import pycolmap, reference_plane

INK = "#172F39"
WHITE = "#FCFCF8"
ORANGE = "#C17227"

@lru_cache(None)
def font(size, bold=False):
    fonts = Path(os.environ.get("WINDIR", "C:/Windows")) / "Fonts"
    for name in (("msyhbd.ttc", "segoeuib.ttf") if bold else ("msyh.ttc", "segoeui.ttf")):
        path = fonts / name
        if path.is_file():
            return ImageFont.truetype(str(path), size)
    return ImageFont.load_default(size=size)


def label(d, xy, s, size=20, color=INK, bold=False, anchor=None):
    d.text(xy,s,font=font(size,bold),fill=color,anchor=anchor,stroke_width=0)


def dot(d, p, r, color, outline=None, width=1):
    x,y = p
    d.ellipse((x-r,y-r,x+r,y+r),fill=color,outline=outline,width=width)


def line_xy(d, xy, color, width):
    for part in np.split(xy,np.where(~np.isfinite(xy).all(axis=1))[0]):
        part=part[np.isfinite(part).all(axis=1)]
        if len(part)>1:
            d.line([tuple(v) for v in part],fill=color,width=width,joint="curve")


SIDE=680


def make_background(model, ref, out, reference_file, *, dense=False):
    vertical_path=model/"vertical.json"
    prior=json.loads(vertical_path.read_text(encoding="utf-8")) if vertical_path.exists() else None
    views,basis,origin,vertical=reference_plane(ref,model,vertical=prior, route_video=reference_file)
    rec=pycolmap.Reconstruction(model)
    route=np.stack([basis@(v["p"]-origin) for v in views])
    span=float(max(np.ptp(route,axis=0)))
    lo=route.min(axis=0);hi=route.max(axis=0)
    scale=(SIDE-150)/max(span,.001)
    mid=(lo+hi)/2
    px0=np.array([SIDE/2,SIDE/2])-mid*[scale,-scale]
    meta=dict(size=SIDE,scale=float(scale),px0=px0.tolist(),basis=basis.tolist(),origin=origin.tolist(),
              route=route.tolist(),reference_views=len(views),model_landmarks=rec.num_points3D(),
              vertical=vertical,frame_times=[v["t"] for v in views])
    if reference_file is not None:
        meta["reference_file"] = reference_file
    detail = None
    if dense:
        from .dense_background import dense_reference_points
        detail = dense_reference_points(rec, ref, route_video=reference_file)
    return write_background(rec, meta, out, detail, plain_background=out / "planning_background.png")


def write_background(rec, layout, out, detail=None, *, plain_background=None):
    """Render both densities in the exact same camera and route coordinate system."""
    meta = layout.copy()
    scale, px0, side = meta["scale"], np.array(meta["px0"]), meta["size"]
    route = np.array(meta["route"])
    basis, origin = np.array(meta["basis"]), np.array(meta["origin"])
    span = float(max(np.ptp(route, axis=0)))
    up = np.cross(basis[0], basis[1])
    camera_h = np.median([(im.projection_center() - origin) @ up for im in rec.images.values() if im.has_pose])

    def project(xy):
        return xy * [scale, -scale] + px0

    def visible_pixels(xyz):
        delta = np.asarray(xyz, dtype=np.float64).reshape(-1, 3) - origin
        delta = delta[np.abs(delta @ up - camera_h) < span * .25]
        screen = np.rint(project(delta @ basis.T))
        inside = ((screen >= 0) & (screen < side)).all(axis=1)
        return screen[inside].astype(np.int32)

    # Accumulate at measured positions. Both modes share clipping and pixel styling.
    points=[v.xyz for v in rec.points3D.values() if v.track.length()>=3 and v.error<=2.2]
    scene=visible_pixels(points)
    hist=np.zeros((side,side),np.float32)
    np.add.at(hist,(scene[:,1],scene[:,0]),1)
    meta["displayed_points"] = len(scene)
    if detail is not None:
        xyz, stats = detail
        extra = visible_pixels(xyz)
        occupied_before = int(np.count_nonzero(hist))
        np.add.at(hist, (extra[:, 1], extra[:, 0]), 1)
        meta["displayed_points"] += len(extra)
        meta["density"] = dict(sparse_visible=len(scene), extra_visible=len(extra),
                               occupied_pixels_before=occupied_before,
                               occupied_pixels_after=int(np.count_nonzero(hist)),
                               reconstruction=stats)
    mask=np.minimum(1,cv2.GaussianBlur(np.minimum(hist,4),(0,0),.95)*1.65)
    bg=np.float32([252,252,248]);fg=np.float32([143,161,155])
    image=Image.fromarray((bg+(fg-bg)*mask[:,:,None]).astype(np.uint8))
    if plain_background is not None:
        image.save(plain_background, format="PNG")
    d=ImageDraw.Draw(image)
    rp=project(route)
    steps=np.flatnonzero(np.diff(meta["frame_times"])>.85)+1
    line_xy(d,np.insert(rp,steps,np.nan,axis=0),ORANGE,6)
    for p,s in [(rp[0],"A"),(rp[-1],"B")]:
        dot(d,p,11,ORANGE,WHITE,2);label(d,p,s,12,WHITE,True,"mm")
    image.save(out/"reference.png")
    (out/"coordinates.json").write_text(json.dumps(meta,separators=(",",":"),allow_nan=False),encoding="utf-8")
    return meta


