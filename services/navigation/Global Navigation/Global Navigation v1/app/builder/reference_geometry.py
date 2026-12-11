"""Build a frozen monocular reference map from one continuous walk."""
from pathlib import Path
import csv
import hashlib
import json
import math
import sqlite3
import time

import av
import cv2
import numpy as np

import pycolmap as pc


def save_json(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2), encoding="utf-8")


def mapping_size(width, height):
    # Preserve the exact aspect ratio expected by the live camera interface.
    ratio = math.gcd(width, height)
    unit_w, unit_h = width // ratio, height // ratio
    factor = min(ratio, max(1, 1280 // max(unit_w, unit_h)))
    return unit_w * factor, unit_h * factor


def keyframes(source, output, observer=None):
    images = output / "images"
    images.mkdir()
    entries = []
    duration_s = None
    last_preview = -float("inf")
    last_preview_frame = None

    def notify_frame():
        nonlocal last_preview, last_preview_frame
        name, index, seconds = entries[-1]
        observer("frames", image=images / name, frame=index, seconds=seconds,
                 keyframes=len(entries), duration_s=duration_s)
        last_preview = time.monotonic()
        last_preview_frame = index

    def store(i, t, rgb):
        name = f"r{i:06d}.jpg"
        ok, jpg = cv2.imencode(".jpg", rgb, [cv2.IMWRITE_JPEG_QUALITY, 96])
        if not ok:
            raise RuntimeError(f"无法保存建图帧 {i}。")
        jpg.tofile(images / name)
        entries.append((name, i, t))
        if observer is not None and time.monotonic() - last_preview >= .35:
            notify_frame()

    with av.open(str(source)) as clip:
        if not clip.streams.video:
            raise ValueError("输入文件没有视频轨。")
        stream = clip.streams.video[0]
        if observer is not None:
            if stream.duration is not None and stream.time_base is not None:
                duration_s = float(stream.duration * stream.time_base)
            elif clip.duration is not None:
                duration_s = clip.duration / av.time_base
        stream.codec_context.thread_count = 2
        last_probe = -float("inf")
        reference_gray = None
        previous = None
        for i, frame in enumerate(clip.decode(stream)):
            if frame.pts is None:
                raise ValueError("建图视频缺少帧时间戳。")
            timestamp = float(frame.pts * stream.time_base)
            if i == 0:
                start = timestamp
                rotation = round(frame.rotation / 90)
                if abs(frame.rotation - 90 * rotation) > .5:
                    raise ValueError("建图视频的画面旋转标记应为 90 度的整数倍。")
                raw_shape = (frame.width, frame.height)
                width, height = mapping_size(*raw_shape)
            t = timestamp - start
            if raw_shape != (frame.width, frame.height) or abs(frame.rotation - 90 * rotation) > .5:
                raise ValueError("建图视频中途改变了分辨率或画面旋转。")
            # Probe at up to 12 Hz and retain roughly 5 Hz along straight stretches.
            previous = (i, t, frame)
            if t < last_probe + .08:
                continue
            last_probe = t
            rgb = frame.to_ndarray(format="bgr24", width=width, height=height)
            if rotation:
                rgb = np.ascontiguousarray(np.rot90(rgb, rotation))
            small = cv2.resize(cv2.cvtColor(rgb, cv2.COLOR_BGR2GRAY), (160, 96))
            changed = reference_gray is None or cv2.norm(reference_gray, small, cv2.NORM_L1) / small.size > 19
            if changed or t - entries[-1][2] >= .2:
                store(i, t, rgb)
                reference_gray = small
        if previous is not None and previous[0] != entries[-1][1]:
            i, t, frame = previous
            rgb = frame.to_ndarray(format="bgr24", width=width, height=height)
            store(i, t, np.ascontiguousarray(np.rot90(rgb, rotation)) if rotation else rgb)
    if observer is not None and entries and last_preview_frame != entries[-1][1]:
        notify_frame()
    if len(entries) < 3:
        raise ValueError("可用画面不足，建图需要从多个不同位置连续拍摄同一场景。")
    with (output / "frames.csv").open("w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(("name", "frame", "time"))
        writer.writerows(entries)
    return entries


def focal_prior(database, *, image_ids=None):
    # The two leading singular values of K.T F K agree for a calibrated camera.
    # Nearly straight-motion pairs can leave focal length unobservable.
    with sqlite3.connect(database) as db:
        w, h = db.execute("SELECT width,height FROM cameras LIMIT 1").fetchone()
        rows = db.execute("SELECT pair_id,F FROM two_view_geometries WHERE rows>100 AND length(F)=72")
        mats = [np.frombuffer(matrix, np.float64).reshape(3,3) for pair_id, matrix in rows
                if image_ids is None or (pair_id // 2147483647 in image_ids
                                         and pair_id % 2147483647 in image_ids)]
    size = max(w,h)
    guess = .9 * size
    if len(mats) < 8:
        return guess, 0
    mats = np.stack(mats)
    if len(mats) > 2500:
        mats = mats[np.linspace(0, len(mats)-1, 2500).astype(int)]
    focals = np.linspace(.4 * size, 1.75 * size, 160)
    costs = []
    for focal in focals:
        K = np.array([[focal,0,w/2], [0,focal,h/2], [0,0,1]])
        sv = np.linalg.svd(K.T @ mats @ K, compute_uv=False)
        costs.append((sv[:,0]-sv[:,1]) / np.maximum(sv[:,0]+sv[:,1], 1e-20))
    costs = np.stack(costs)
    minima = costs.min(axis=0)
    response = np.minimum(costs[0], costs[-1]) - minima
    good = (response > .02) & (minima < .03)
    if good.sum() < 8:
        good = (response > .007) & (minima < .04)
    if good.sum() < 8:
        return guess, 0
    return float(np.median(focals[costs.argmin(axis=0)[good]])), int(good.sum())


def _preview_geometry(rec, entries, by_name, world_up=None):
    """Project a bounded sample of solved camera centers and observed landmarks."""
    names_times = [(name, t) for name, _, t in entries if name in by_name]
    views = [by_name[name] for name, _ in names_times]
    picked = np.linspace(0, len(views) - 1, min(320, len(views)), dtype=int)
    times = [t for _, t in names_times]
    gap_starts = np.flatnonzero(np.diff(times) > .85) + 1
    breaks = np.unique(np.searchsorted(picked, gap_starts)).tolist()
    sampled = [views[i] for i in picked]
    rotations = np.stack([im.cam_from_world().rotation.matrix() for im in sampled])
    centers = np.stack([im.projection_center() for im in sampled])
    up = np.asarray(world_up) if world_up is not None else np.median(-rotations[:, 1], axis=0)
    if not np.all(np.isfinite(up)) or np.linalg.norm(up) < 1e-6:
        up = -rotations[0, 1]
    up = up / np.linalg.norm(up)
    # The same horizontal axes as the navigation view: right and initial forward.
    forwards = rotations[:, 2] - (rotations[:, 2] @ up)[:, None] * up
    valid = np.flatnonzero(np.linalg.norm(forwards, axis=1) > 1e-5)
    forward = forwards[valid[0]] if len(valid) else np.cross(up, rotations[0, 0])
    forward /= np.linalg.norm(forward)
    axes = np.stack([np.cross(forward, up), forward])

    # Select observations along the walk rather than traversing the full point cloud.
    landmarks = {}
    for index in np.linspace(0, len(sampled) - 1, min(48, len(sampled)), dtype=int):
        im = sampled[index]
        observations = im.get_observation_point2D_idxs()
        for j in np.linspace(0, len(observations) - 1, min(12, len(observations)), dtype=int):
            point_id = im.point2D(observations[j]).point3D_id
            if point_id not in landmarks:
                landmarks[point_id] = rec.point3D(point_id).xyz

    def project(xyz):
        xy = (xyz - centers[0]) @ axes.T
        return xy[np.isfinite(xy).all(axis=1)].round(5).tolist()

    points = np.asarray(list(landmarks.values())).reshape(-1, 3)
    return dict(route=project(centers), points=project(points), breaks=breaks,
                registered=rec.num_reg_images(), landmarks=rec.num_points3D())


def _report_geometry(observer, stage, rec, entries, by_name, world_up=None):
    # Some degenerate views can be reconstructed but have no horizontal projection.
    # The optional display must not affect validation or publication of the actual map.
    counts = dict(keyframes=len(entries), registered=rec.num_reg_images(), landmarks=rec.num_points3D())
    try:
        counts["geometry"] = _preview_geometry(rec, entries, by_name, world_up)
    except (IndexError, ValueError, RuntimeError, ArithmeticError):
        pass
    observer(stage, **counts)


def recover_geometry(output, entries, observer=None):
    pc.logging.minloglevel = int(pc.logging.WARNING)
    database = output / "database.db"
    images = output / "images"
    reader = pc.ImageReaderOptions()
    reader.camera_model = "SIMPLE_PINHOLE"
    reader.default_focal_length_factor = .9
    extractor = pc.FeatureExtractionOptions()
    extractor.num_threads = 6
    extractor.sift.first_octave = -1
    extractor.sift.max_num_features = 5200
    if observer is not None:
        observer("features", keyframes=len(entries))
    print(f"[建图] 提取 {len(entries)} 张关键帧的 SIFT 特征", flush=True)
    pc.extract_features(database, images, camera_mode=pc.CameraMode.SINGLE, reader_options=reader,
                        extraction_options=extractor, device=pc.Device.cpu)
    match = pc.FeatureMatchingOptions()
    match.num_threads = 5
    pairs = pc.SequentialPairingOptions()
    pairs.overlap = 7
    pairs.quadratic_overlap = True
    pairs.num_threads = 3
    if observer is not None:
        observer("matching", keyframes=len(entries), feature_db=str(database))
    print("[建图] 匹配关键帧，估计镜头焦距", flush=True)
    pc.match_sequential(database, match, pairs, device=pc.Device.cpu)
    focal, informative_pairs = focal_prior(database)
    with sqlite3.connect(database) as sql:
        verified_pairs = sql.execute("SELECT COUNT(*) FROM two_view_geometries WHERE rows >= 15").fetchone()[0]
    if verified_pairs < 2:
        raise ValueError("视频中相邻视角之间可匹配的固定特征太少。")
    with pc.Database.open(database) as db:
        camera = db.read_all_cameras()[0]
        camera.params = [focal, camera.width/2, camera.height/2]
        camera.has_prior_focal_length = bool(informative_pairs)
        db.update_camera(camera)
    opts = pc.GlobalPipelineOptions()
    opts.num_threads = 5
    opts.random_seed = 13
    mapper = opts.mapper
    mapper.num_threads = 5
    mapper.random_seed = mapper.global_positioning.random_seed = 13
    mapper.global_positioning.use_gpu = False
    mapper.bundle_adjustment.ceres.use_gpu = False
    mapper.bundle_adjustment.refine_focal_length = not informative_pairs
    mapper.bundle_adjustment.refine_extra_params = False
    mapper.keep_max_num_tracks = 39000
    mapper.ba_num_iterations = 3
    mapper.skip_retriangulation = True
    global_dir = output / "global"
    global_dir.mkdir()
    if observer is not None:
        observer("solve", keyframes=len(entries), pairs=verified_pairs)
    print("[建图] 用 GLOMAP 计算参考路线的全局位置和方向", flush=True)
    models = pc.global_mapping(database, images, global_dir, opts)
    if not models:
        raise ValueError("无法重建一条连通路线。请边走边拍，让相邻画面能看到相同的固定物体。")
    winner = max(models.values(), key=lambda m:m.num_reg_images())
    if winner.num_points3D() < 18:
        raise ValueError("地图里的可用三维地标不足以支撑定位。")
    if observer is None:
        registered = {im.name for im in winner.images.values() if im.has_pose}
    else:
        registered = {im.name: im for im in winner.images.values() if im.has_pose}
    times = [t for name, _, t in entries if name in registered]
    missing_time = max(np.diff([entries[0][2], *times, entries[-1][2]]))
    duration = entries[-1][2]
    if missing_time > max(2., .15 * duration):
        raise ValueError(f"参考路线中有 {missing_time:.1f} 秒缺少相连的相机位姿，请放慢该段移动并保留固定参照。")
    camera = next(iter(winner.cameras.values()))
    if not np.all(np.isfinite(camera.params)) or not .25 < camera.params[0]/max(camera.width,camera.height) < 4:
        raise ValueError("从这段视频估出的镜头焦距不可靠。")
    with pc.Database.open(database) as db:
        db.update_camera(camera)
    frozen = output / "sparse/0"
    frozen.mkdir(parents=True)
    if observer is not None:
        _report_geometry(observer, "triangulate", winner, entries, registered)
    del registered
    print("[建图] 固定参考位姿并重新三角测量地标",flush=True)
    refine = pc.IncrementalPipelineOptions()
    refine.num_threads = 4
    refine.ba_global_max_refinements = 2
    rec = pc.triangulate_points(winner, database, images, frozen, options=refine,refine_intrinsics=False)
    if rec.num_points3D()<18 or not np.isfinite(rec.compute_mean_reprojection_error()):
        raise ValueError("固定相机位姿后未能保留足够的可用地标。")
    return rec, informative_pairs, float(missing_time)


def level_diagnostics(rec, images):
    # Reuse the same line-plane estimator that draws the horizontal navigation view.
    from .route_plane import upright_direction
    ims = sorted((im for im in rec.images.values() if im.has_pose), key=lambda im:im.name)
    selected = np.unique(np.linspace(0, len(ims)-1, min(64, len(ims)), dtype=int))
    directions = []
    for i in selected:
        im = ims[i]
        rotation = im.cam_from_world().rotation.matrix()
        view = {"name":im.name, "up":-rotation[1], "R":rotation,
                "K":rec.cameras[im.camera_id].calibration_matrix()}
        direction, stats = upright_direction([view], images)
        if stats.get("inlier_lines", 0) >= max(8, .4 * stats["lines"]):
            directions.append(direction)
    if len(directions) < 4:
        # Let the visualization choose its pooled line fit / camera-up fallback.
        return None
    directions = np.asarray(directions)
    up = np.median(directions, axis=0)
    up /= np.linalg.norm(up)
    deviations = np.degrees(np.arccos(np.clip(directions @ up, -1, 1)))
    return {"world_up":up.tolist(), "method":"per-frame vertical lines in reference RGB",
            "views_measured":len(directions), "views_sampled":len(selected),
            "vertical_scatter_deg_p50":float(np.median(deviations)),
            "vertical_scatter_deg_p95":float(np.percentile(deviations, 95))}


def build_reference(video: Path, output: Path, observer=None):
    video, output = Path(video).resolve(), Path(output).resolve()
    if not video.is_file():
        raise FileNotFoundError(f"找不到建图视频：{video}")
    output.mkdir(parents=True, exist_ok=True)
    if any((output / item).exists() for item in ("database.db", "images", "sparse", "global", "frozen.json")):
        raise FileExistsError(f"建图临时目录已包含重建数据：{output}")
    entries = keyframes(video, output, observer)
    rec, fit_pairs, gap = recover_geometry(output, entries, observer)
    camera = next(iter(rec.cameras.values()))
    model = output / "sparse/0"
    vertical = level_diagnostics(rec, output / "images")
    if vertical:
        save_json(model / "vertical.json", vertical)
        if vertical["views_measured"] >= 10 and vertical["vertical_scatter_deg_p95"] > 15:
            print("[建图] 参考图中不同路段的竖直方向差异较大，请核对路线拐弯和楼层。", flush=True)
    by_name = {im.name:im for im in rec.images.values() if im.has_pose}
    if observer is not None:
        _report_geometry(observer, "geometry", rec, entries, by_name,
                         vertical["world_up"] if vertical else None)
    with (model / "reference_poses.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow("name,t,x,y,z,fx,fy,fz,ux,uy,uz,n3d".split(","))
        for name, _, t in entries:
            if name in by_name:
                im = by_name[name]
                rotation = im.cam_from_world().rotation.matrix()
                writer.writerow((name, t, *im.projection_center(), *rotation[2], *-rotation[1], im.num_points3D))
    with video.open("rb") as f:
        digest = hashlib.file_digest(f,"sha256").hexdigest()
    info = dict(reference_file=video.name, sha256=digest, keyframes=len(entries), registered=rec.num_reg_images(),
                landmarks=rec.num_points3D(), observations=rec.compute_num_observations(),
                mean_reprojection_px=rec.compute_mean_reprojection_error(), camera_model=camera.model_name,
                intrinsics=camera.params.tolist(), units="monocular arbitrary", calibration_informative_pairs=fit_pairs,
                maximum_reference_gap_s=gap, duration_s=entries[-1][2],
                scene_vertical=vertical)
    save_json(output/"frozen.json", info)
    print(f"[建图] 已恢复 {info['registered']}/{info['keyframes']} 个参考位姿，{info['landmarks']} 个地标",flush=True)
    return info

