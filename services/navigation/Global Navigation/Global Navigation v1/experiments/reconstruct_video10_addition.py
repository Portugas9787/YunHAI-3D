"""Reconstruct video10 with its navigation camera, then align it to the current map."""

import argparse
import csv
import hashlib
import json
from pathlib import Path
import sqlite3
import sys

import av
from av.video.reformatter import VideoReformatter
import cv2
import numpy as np
import pycolmap as pc


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "app"))
from builder.multi_geometry import _extract, _match
from tracker.navigation_assets import resolve_query_camera
from tracker.online import tracking_gray


def collect(video, work, camera):
    (work / "images").mkdir()
    records = []
    converter = VideoReformatter()
    following = 0.
    with av.open(str(video)) as clip:
        stream = clip.streams.video[0]
        stream.codec_context.thread_count = 4
        for index, frame in enumerate(clip.decode(stream)):
            if index == 0:
                origin = frame.pts
            time = float((frame.pts-origin)*stream.time_base)
            if time+1e-5 < following:
                continue
            name = f"{video.stem}_{index:06d}.jpg"
            gray = tracking_gray(frame, camera.width, camera.height, converter)
            ok, image = cv2.imencode(".jpg", gray, [cv2.IMWRITE_JPEG_QUALITY, 96])
            if not ok:
                raise ValueError(f"Cannot save reference frame {index}")
            image.tofile(work / "images" / name)
            records.append({"name": name, "frame": index, "time": time, "source": video.name})
            following = time+(.12 if 11.5 <= time <= 17.7 else .23)
    with (work / "frames.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=records[0].keys())
        writer.writeheader()
        writer.writerows(records)
    return records


def reconstruct(video, base, work):
    work.mkdir(parents=True, exist_ok=False)
    camera = resolve_query_camera(base / "sparse/0", map_dir=base)
    cv2.setNumThreads(1)
    rows = collect(video, work, camera)
    print(f"Collected {len(rows)} calibrated frames", flush=True)
    _extract(work, max_num_features=2600)
    with pc.Database.open(work / "database.db") as database:
        stored, = database.read_all_cameras()
        stored.params = camera.params
        stored.has_prior_focal_length = True
        database.update_camera(stored)
    pairs = work / "pairs.txt"
    with pairs.open("w", encoding="ascii") as stream:
        for i, row in enumerate(rows):
            for other in rows[i+1:i+11]:
                stream.write(f"{row['name']} {other['name']}\n")
            for j in (13, 17, 23, 36):
                if i+j < len(rows):
                    stream.write(f"{row['name']} {rows[i+j]['name']}\n")
    _match(work, pairs)
    print("Solving the temporal reconstruction", flush=True)
    options = pc.IncrementalPipelineOptions()
    options.num_threads = 6
    options.ba_use_gpu = False
    options.ba_refine_focal_length = False
    options.ba_refine_principal_point = False
    options.ba_refine_extra_params = False
    options.ba_global_max_num_iterations = 36
    options.ba_global_max_refinements = 2
    options.max_num_models = 8
    options.min_model_size = 9
    options.mapper.init_min_tri_angle = 5.
    options.mapper.filter_min_tri_angle = 1.1
    options.mapper.filter_max_reproj_error = 2.8
    options.random_seed = 73
    models = work / "models"
    models.mkdir()
    result = pc.incremental_mapping(work / "database.db", work / "images", models, options)
    times = {r["name"]:r["time"] for r in rows}
    stats = []
    for i, model in result.items():
        registered = sorted(times[model.image(j).name] for j in model.reg_image_ids())
        stats.append(dict(model=i, frames=len(registered), landmarks=model.num_points3D(),
                          time_range=[registered[0], registered[-1]],
                          gap_frames=sum(13<=t<=16 for t in registered)))
    (work / "reconstruction.json").write_text(json.dumps(stats, indent=2)+"\n", encoding="utf-8")
    print(json.dumps(stats), flush=True)


def read_anchors(path):
    with path.open(encoding="utf-8", newline="") as stream:
        rows = {}
        for row in csv.DictReader(stream):
            if (row["valid"] == "1" and int(row["inliers"]) >= 45
                    and float(row["median_px"]) <= 1.65
                    and int(row["bins"]) >= 6):
                rows[int(row["frame"])] = [np.array([float(row[k+x]) for x in "xyz"]) for k in "cfu"]
    return rows


def fit_alignment(model, records, anchors, extra=None):
    images = sorted((model.image(i) for i in model.reg_image_ids()), key=lambda i: records[i.name]["frame"])
    checked = [im for im in images if int(records[im.name]["frame"]) in anchors]
    if len(checked) < 15:
        return None
    known = [anchors[int(records[im.name]["frame"])] for im in checked]
    local = np.stack([im.projection_center() for im in checked])
    world, forward, up = map(np.stack, zip(*known))
    if np.max(np.linalg.norm(world-world.mean(axis=0), axis=1)) < .4:
        return None
    train = np.arange(len(checked))%4 != 1
    opts = pc.RANSACOptions(max_error=.10, min_inlier_ratio=.55, min_num_trials=1000,
                            max_num_trials=4000, random_seed=73)
    answer = pc.estimate_sim3d_robust(local[train], world[train], opts)
    if answer is None:
        return None
    transform = answer["tgt_from_src"]
    positions = transform * local
    rotation = transform.rotation.matrix()
    matrices = np.stack([im.cam_from_world().rotation.matrix() for im in checked])
    angles = np.maximum(np.arccos(np.clip(np.einsum("ij,ij->i", matrices[:,2] @ rotation.T, forward), -1, 1)),
                        np.arccos(np.clip(np.einsum("ij,ij->i", -matrices[:,1] @ rotation.T, up), -1, 1)))
    delta = np.linalg.norm(positions-world, axis=1)
    angular_deg = np.degrees(angles)
    supported = (delta < .12) & (angular_deg < 7.)
    validation = ~train
    if np.count_nonzero(supported) < 15 or np.mean(supported[validation]) < .75:
        return None
    time_anchors = [float(records[im.name]["time"]) for im, keep in zip(checked,supported) if keep]
    failed = {im.name for im, keep in zip(checked,supported) if not keep}
    # Weaker single-image fixes extend coverage only if they agree with the
    # similarity already checked on the stronger, separated trajectory poses.
    extended = 0
    if extra:
        for im in images:
            frame = int(records[im.name]["frame"])
            if frame not in extra or frame in anchors:
                continue
            center, front, up_reference = extra[frame]
            basis = im.cam_from_world().rotation.matrix()
            error = np.linalg.norm(transform * im.projection_center() - center)
            if (error < .12 and (rotation @ basis[2]) @ front > np.cos(np.deg2rad(7.))
                    and (-rotation @ basis[1]) @ up_reference > np.cos(np.deg2rad(7.))):
                time_anchors.append(float(records[im.name]["time"]))
                extended += 1
    time_anchors = np.sort(time_anchors)
    approved = {}
    for im in images:
        if im.name in failed:
            continue
        time = float(records[im.name]["time"])
        index = np.searchsorted(time_anchors, time)
        near = time_anchors[max(0,index-1):min(len(time_anchors),index+1)]
        if np.min(np.abs(near-time)) <= .6 or (len(near)==2 and near[1]-near[0] <= 6.):
            approved[im.image_id] = time
    return transform, approved, {
        "anchor_frames": len(checked), "anchor_consistent": int(supported.sum()),
        "alignment_check_frames": int(validation.sum()),
        "alignment_check_position_median_map_units": float(np.median(delta[validation])),
        "alignment_check_angle_median_deg": float(np.median(angular_deg[validation])),
        "additional_agreeing_anchors": extended,
        "scale": float(transform.scale), "frames_with_nearby_alignment": len(approved),
    }


def export_aligned(video, base, work, pose_log, extra_anchors=None):
    with (work / "frames.csv").open(encoding="utf-8", newline="") as stream:
        records = {r["name"]:r for r in csv.DictReader(stream)}
    anchors = read_anchors(pose_log)
    extra = ({int(key):list(map(np.asarray, axes))
              for key,axes in json.loads(extra_anchors.read_bytes()).items()} if extra_anchors else {})
    ranked = []
    for source in sorted((work / "models").glob("*/cameras.bin")):
        model = pc.Reconstruction(source.parent)
        fit = fit_alignment(model, records, anchors, extra)
        if fit is not None:
            count = sum(13<=t<=16 for t in fit[1].values())
            ranked.append(((count,len(fit[1])), model, fit, source.parent.name))
    if not ranked:
        raise ValueError("No temporal reconstruction aligned consistently to the existing map")
    database = (work/"database.db").as_uri()+"?mode=ro"
    point_ids, points, descriptors, refs = [], [], [], []
    accepted_errors, ref_names, camera_ids, times, evidence = [], [], [], [], []
    claimed = set()
    with sqlite3.connect(database, uri=True) as pool:
        for _, model, (transform, approved, check), selected in sorted(ranked, key=lambda v:v[0], reverse=True):
            images = [model.image(i) for i in sorted(approved, key=approved.get)
                      if model.image(i).name not in claimed]
            if len(images) < 3:
                continue
            ref_ids = {}
            features = {}
            centers = {}
            for im in images:
                n, cols, blob = pool.execute("select rows,cols,data from descriptors where image_id=?",
                                             (im.image_id,)).fetchone()
                features[im.image_id] = np.frombuffer(blob,np.uint8).reshape(n,cols)
                ref_ids[im.image_id] = len(ref_names)
                centers[im.image_id] = im.projection_center()
                claimed.add(im.name)
                ref_names.append(im.name)
                camera_ids.append(im.camera_id)
                times.append(approved[im.image_id])
            for p in model.points3D.values():
                if not p.has_error() or not 0 <= p.error <= 2.2:
                    continue
                obs = [o for o in p.track.elements if o.image_id in ref_ids
                       and features[o.image_id][o.point2D_idx].any()]
                if len({o.image_id for o in obs}) < 3:
                    continue
                rays = np.stack([p.xyz-centers[o.image_id] for o in obs])
                rays /= np.linalg.norm(rays,axis=1,keepdims=True)
                if np.min(rays @ rays.T) > np.cos(np.deg2rad(1.3)):
                    continue
                xyz = transform * p.xyz
                label = len(accepted_errors)
                accepted_errors.append(p.error)
                for o in obs:
                    point_ids.append(label)
                    points.append(xyz)
                    descriptors.append(features[o.image_id][o.point2D_idx])
                    refs.append(ref_ids[o.image_id])
            evidence.append(dict(model=selected, **check))
    if len(accepted_errors) < 30:
        raise ValueError("Too few approved three-view landmarks to publish")
    frozen = hashlib.sha256((base/"frozen.json").read_bytes()).hexdigest()
    bank = work/"video10_landmarks.npz"
    np.savez_compressed(bank, frozen_sha256=np.array(frozen),
                        ref_names=np.asarray(ref_names), camera_ids=np.asarray(camera_ids,np.int32),
                        ref_ids=np.asarray(refs,np.int32), landmark_ids=np.asarray(point_ids,np.int64),
                        xyz=np.asarray(points,np.float32), desc=np.asarray(descriptors,np.uint8))
    observed_views = set(refs)
    with video.open("rb") as f:
        source_sha = hashlib.file_digest(f,"sha256").hexdigest()
    report = dict(source=video.name, source_sha256=source_sha, frozen_sha256=frozen,
                  components=evidence, sampled=len(records), registered=len(ref_names),
                  retained_views=len(observed_views), landmarks=len(accepted_errors), observations=len(refs),
                  reprojection_px_median=float(np.median(accepted_errors)),
                  focus_retained_views=sum(13<=times[i]<=16 for i in observed_views))
    bank.with_suffix(".json").write_text(json.dumps(report,indent=2)+"\n",encoding="utf-8")
    print(json.dumps(report),flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("video", type=Path)
    cli.add_argument("base", type=Path)
    cli.add_argument("work", type=Path)
    cli.add_argument("--pose-log", type=Path)
    cli.add_argument("--extra-anchors", type=Path)
    args = cli.parse_args()
    if args.pose_log:
        export_aligned(args.video.resolve(), args.base.resolve(), args.work.resolve(), args.pose_log.resolve(),
                       args.extra_anchors.resolve() if args.extra_anchors else None)
    else:
        reconstruct(args.video.resolve(), args.base.resolve(), args.work.resolve())
