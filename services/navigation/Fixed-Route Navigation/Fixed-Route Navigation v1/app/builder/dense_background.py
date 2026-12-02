"""Add three-view RGB measurements to the offline navigation background."""
from functools import lru_cache
import csv
from pathlib import Path
import time

import cv2
import numpy as np


def _textured_samples(gray, cell=4):
    # At most one corner per small tile, even where a poster is full of texture.
    strength = cv2.cornerMinEigenVal(gray, 5)
    height, width = gray.shape
    rows, cols = height // cell, width // cell
    tiles = strength[:rows * cell, :cols * cell].reshape(rows, cell, cols, cell)
    tiles = tiles.transpose(0, 2, 1, 3).reshape(rows, cols, cell * cell)
    best = tiles.argmax(axis=2)
    yy, xx = np.indices(best.shape)
    x = xx * cell + best % cell
    y = yy * cell + best // cell
    good = ((strength[y, x] > .000075) & (x > 9) & (y > 9)
            & (x < width - 10) & (y < height - 10))
    return np.column_stack((x[good], y[good])).astype(np.float32)


def _project(points, pose, K):
    q = points @ pose[:, :3].T + pose[:, 3]
    with np.errstate(invalid="ignore", divide="ignore"):
        xy = (q[:, :2] / q[:, 2:]) * [K[0, 0], K[1, 1]] + K[:2, 2]
    return xy, q[:, 2]


def _neighbor(candidates, index, anchors, centers, poses, K, size, times):
    ray = anchors - centers[index]
    rays = ray / np.maximum(np.linalg.norm(ray, axis=1, keepdims=True), 1e-12)
    selected, best = None, float("inf")
    for j in candidates:
        if abs(times[j] - times[index]) > 3.0:
            break
        if poses[j][2, :3] @ poses[index][2, :3] < .86:
            continue
        xy, depth = _project(anchors, poses[j], K)
        visible = (depth > 0) & (xy > 10).all(axis=1) & (xy < size - 10).all(axis=1)
        if visible.sum() < max(8, len(anchors) * .5):
            continue
        other = anchors[visible] - centers[j]
        other /= np.maximum(np.linalg.norm(other, axis=1, keepdims=True), 1e-12)
        cosine = np.clip((rays[visible] * other).sum(axis=1), -1, 1)
        angle = np.degrees(np.arccos(np.median(cosine)))
        if not 1.15 <= angle <= 12:
            continue
        cost = abs(np.log(angle / 2.2)) + .8 * (1 - visible.mean())
        if cost < best:
            selected, best = j, cost
    return selected


def _track(source, other, pixels, predicted):
    # Seed the search using the known camera motion and a typical feature depth.
    options = dict(winSize=(17, 17), maxLevel=3,
                   criteria=(cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 18, .025),
                   flags=cv2.OPTFLOW_USE_INITIAL_FLOW)
    xy = np.ascontiguousarray(pixels[:, None, :], dtype=np.float32)
    seed = np.ascontiguousarray(predicted[:, None, :], dtype=np.float32)
    tracked, forward, difference = cv2.calcOpticalFlowPyrLK(source, other, xy, seed, **options)
    back, reverse, reverse_diff = cv2.calcOpticalFlowPyrLK(other, source, tracked, xy.copy(), **options)
    tracked = tracked[:, 0]
    valid = ((forward.ravel() == 1) & (reverse.ravel() == 1)
             & (difference.ravel() < 13) & (reverse_diff.ravel() < 13)
             & (np.linalg.norm(back[:, 0] - pixels, axis=1) < .65)
             & (tracked > 8).all(axis=1)
             & (tracked < np.array(other.shape[::-1]) - 8).all(axis=1))
    return tracked, valid


def _three_view_points(gray, pixels, anchors, index, neighbors, poses, centers, K):
    # Center depth seeds only optical flow. Every accepted 3D position is triangulated
    # from matched image pixels and checked against the third actual view.
    indices = [neighbors[0], index, neighbors[1]]
    camera_rays = (pixels - K[:2, 2]) / [K[0, 0], K[1, 1]]
    rays = np.column_stack((camera_rays, np.ones(len(pixels))))
    sparse_pixels, depths = _project(anchors, poses[index], K)
    nearest = cv2.flann_Index(sparse_pixels.astype(np.float32), dict(algorithm=1, trees=2))
    ids, _ = nearest.knnSearch(pixels, 3, params=dict(checks=12))
    seeded_depths = np.median(depths[ids], axis=1)
    predicted_world = (rays * seeded_depths[:, None] - poses[index][:, 3]) @ poses[index][:, :3]
    observations = {index: pixels}
    valid = np.ones(len(pixels), dtype=bool)
    for j in neighbors:
        predicted, z = _project(predicted_world, poses[j], K)
        plausible = (z > 0) & np.isfinite(predicted).all(axis=1)
        predicted[~plausible] = pixels[~plausible]
        # Rotate the neighbor around its optical center so LK compares similarly
        # oriented patches even at a corner. Return pixels to the original view.
        rotation = poses[index][:, :3] @ poses[j][:, :3].T
        H = K @ rotation @ np.linalg.inv(K)
        shape = gray(index).shape
        aligned = cv2.warpPerspective(gray(j), H, tuple(shape[::-1]))
        prediction = cv2.perspectiveTransform(predicted[:, None, :], H)[:, 0]
        observed, ok = _track(gray(index), aligned, pixels, prediction)
        observed = cv2.perspectiveTransform(observed[:, None, :], np.linalg.inv(H))[:, 0]
        ok &= (observed > 9).all(axis=1) & (observed < np.array(shape[::-1]) - 9).all(axis=1)
        observations[j] = observed
        valid &= ok & plausible
    if not valid.any():
        return np.empty((0, 3)), np.empty(0)
    left, right = neighbors
    uv = {j: observations[j][valid].astype(float) for j in indices}
    hom = cv2.triangulatePoints(K @ poses[left], K @ poses[right], uv[left].T, uv[right].T)
    with np.errstate(invalid="ignore", divide="ignore"):
        xyz = (hom[:3] / hom[3:]).T
    valid = np.isfinite(xyz).all(axis=1)
    residuals = []
    for j in indices:
        p, z = _project(xyz, poses[j], K)
        error = np.linalg.norm(p - uv[j], axis=1)
        valid &= (z > 0) & (error < 1.15)
        residuals.append(error)
    a, b = xyz - centers[left], xyz - centers[right]
    cosine = (a * b).sum(axis=1) / np.maximum(np.linalg.norm(a, axis=1) * np.linalg.norm(b, axis=1), 1e-12)
    valid &= (cosine < np.cos(np.deg2rad(2.5))) & (cosine > np.cos(np.deg2rad(40)))
    return xyz[valid], residuals[1][valid]


def dense_reference_points(rec, ref_path, *, on_triplet=None, route_video=None):
    """Return measured points; optionally report each accepted batch and its three observing images."""
    started = time.perf_counter()
    ref_path = Path(ref_path)
    with (ref_path / "frames.csv").open(encoding="utf-8-sig") as f:
        times_by_name = {r["name"]: float(r["time"]) for r in csv.DictReader(f)
                         if not route_video or not r.get("source") or r["source"] == route_video}
    views = sorted((im for im in rec.images.values() if im.has_pose and im.name in times_by_name),
                   key=lambda im: times_by_name[im.name])
    cameras = {im.camera_id for im in views}
    if len(cameras) != 1:
        raise ValueError("生成半稠密底图需要用同一台固定内参的相机拍摄参考视频。")
    camera = rec.camera(next(iter(cameras)))
    if camera.model_name not in ("SIMPLE_PINHOLE", "PINHOLE"):
        raise ValueError("生成半稠密底图需要符合针孔模型的参考图像。")
    size = np.maximum(1, np.rint(np.array([camera.width, camera.height]) *
                                 min(1., 960 / max(camera.width, camera.height)))).astype(int)
    K = camera.calibration_matrix().copy()
    K[:2] *= (size / [camera.width, camera.height])[:, None]
    K[:2, 2] -= .5  # COLMAP image coordinates put the first pixel center at (0.5, 0.5).
    poses = np.stack([im.cam_from_world().matrix() for im in views])
    centers = np.stack([im.projection_center() for im in views])
    times = np.array([times_by_name[im.name] for im in views])
    candidates = np.arange(1, len(views) - 1)

    @lru_cache(maxsize=9)
    def gray(i):
        payload = np.fromfile(ref_path / "images" / views[i].name, dtype=np.uint8)
        img = cv2.imdecode(payload, cv2.IMREAD_GRAYSCALE)
        if img is None:
            raise ValueError(f"无法读取参考图像 {views[i].name}")
        return cv2.resize(img, tuple(size), interpolation=cv2.INTER_AREA)

    points, errors = [], []
    tested = accepted = groups = 0
    for i in candidates:
        obs = np.asarray(views[i].get_observation_point2D_idxs())
        if len(obs) < 15:
            continue
        sample = obs[np.linspace(0, len(obs) - 1, min(360, len(obs)), dtype=int)]
        anchors = np.stack([rec.point3D(views[i].point2D(k).point3D_id).xyz for k in sample])
        _, depths = _project(anchors, poses[i], K)
        anchors, depths = anchors[depths > 0], depths[depths > 0]
        if len(depths) < 12:
            continue
        before = _neighbor(range(i - 1, max(-1, i - 21), -1), i, anchors, centers, poses, K, size, times)
        after = _neighbor(range(i + 1, min(len(views), i + 21)), i, anchors, centers, poses, K, size, times)
        if before is None or after is None:
            continue
        pixels = _textured_samples(gray(i))
        if not len(pixels):
            continue
        xyz, heldout = _three_view_points(gray, pixels, anchors, i, (before, after), poses, centers, K)
        tested += len(pixels)
        accepted += len(xyz)
        if len(xyz):
            groups += 1
            points.append(xyz.astype(np.float32))
            errors.append(heldout.astype(np.float32))
            if on_triplet is not None:
                on_triplet(points[-1], (views[before].name, views[i].name, views[after].name))

    xyz = np.concatenate(points) if points else np.empty((0, 3), dtype=np.float32)
    voxel = float(max(np.ptp(centers, axis=0).max() / 1800, 1e-8))
    if len(xyz):
        cells = np.floor((xyz - centers[0]) / voxel).astype(np.int64)
        _, representatives = np.unique(cells, axis=0, return_index=True)
        xyz = xyz[np.sort(representatives)]
    err = np.concatenate(errors) if errors else np.empty(0)
    stats = dict(method="three_view_optical_flow", working_size=size.tolist(), tested_samples=tested,
                 accepted_observations=accepted, contributing_triplets=groups, points=len(xyz),
                 voxel=voxel, max_reprojection_px=1.15, min_parallax_deg=2.5,
                 third_view_reprojection_p95_px=float(np.percentile(err, 95)) if len(err) else None,
                 elapsed_s=round(time.perf_counter() - started, 3))
    return xyz, stats
