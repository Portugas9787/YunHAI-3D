"""Read-only, one-frame PnP diagnostic using streamed COLMAP binary records.

No Reconstruction object is loaded; no database/model/pose is modified. The
reported fit tests consistency with the candidate's points, not world accuracy.
"""
import os
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
from collections import Counter, defaultdict
import csv
from datetime import datetime, timezone
import json
from pathlib import Path
import sqlite3
import struct
import time

import cv2
import numpy as np
import pycolmap as pc

ROOT = Path(__file__).resolve().parents[1]
STAGE = ROOT / ".cache/all_videos_20261203/reconstruction"
MODEL = ROOT / ".cache/all_videos_20261203/candidates/anchored/sparse/0"
OUTPUT = ROOT / "results/all_videos_20261203/single_frame_pnp_probe.json"
QUERY = "s000_00004474.jpg"
FIT_REFS = ["s000_00004453.jpg", "s000_00004460.jpg", "s000_00004487.jpg", "s000_00004507.jpg"]
CROSS_REFS = ["s004_00002977.jpg", "s004_00003151.jpg"]
PAIR_BASE = 2147483647


def read_camera(path):
    with path.open("rb") as stream:
        count = struct.unpack("<Q", stream.read(8))[0]
        ident, model, width, height = struct.unpack("<IiQQ", stream.read(24))
        if count != 1 or ident != 1 or model != 0 or (width, height) != (960, 540):
            raise ValueError("Expected the closed single SIMPLE_PINHOLE 960x540 baseline")
        params = struct.unpack("<ddd", stream.read(24))
        if stream.read(1):
            raise ValueError("Unexpected camera bytes")
    return pc.Camera(camera_id=ident, model="SIMPLE_PINHOLE", width=width, height=height, params=params)


def read_selected_images(path, wanted, *, require_all=True):
    found = {}
    with path.open("rb") as stream:
        count = struct.unpack("<Q", stream.read(8))[0]
        for _ in range(count):
            header = struct.unpack("<idddddddi", stream.read(64))
            name = bytearray()
            while (char := stream.read(1)) != b"\0":
                if not char or len(name) > 1000:
                    raise ValueError("Invalid image binary name")
                name.extend(char)
            name = name.decode()
            n = struct.unpack("<Q", stream.read(8))[0]
            if n > 100000:
                raise ValueError("Unexpected image keypoint count")
            if name in wanted:
                data = np.frombuffer(stream.read(24 * n), dtype=[("xy", "<f8", (2,)), ("point", "<i8")]).copy()
                q = np.array(header[1:5])
                pose = pc.Rigid3d(pc.Rotation3d(np.r_[q[1:], q[0]]), np.array(header[5:8]))
                found[name] = dict(image_id=header[0], camera_id=header[-1], data=data, pose=pose)
            else:
                stream.seek(24 * n, 1)
        if stream.tell() != path.stat().st_size:
            raise ValueError("Unexpected image file trailing bytes")
    if require_all and set(found) != set(wanted):
        raise ValueError("A required reference/query image is unregistered")
    return found


def read_selected_points(path, wanted):
    found = {}
    with path.open("rb") as stream:
        count = struct.unpack("<Q", stream.read(8))[0]
        for _ in range(count):
            record = struct.unpack("<QdddBBBd", stream.read(43))
            track_size = struct.unpack("<Q", stream.read(8))[0]
            if record[0] in wanted:
                found[record[0]] = dict(xyz=np.array(record[1:4]), error=record[-1], track_size=track_size)
            stream.seek(8 * track_size, 1)
        if stream.tell() != path.stat().st_size:
            raise ValueError("Unexpected point file trailing bytes")
    return found, count


def read_matches(db, ids, query, reference):
    a, b = ids[query], ids[reference]
    pid = min(a, b) * PAIR_BASE + max(a, b)
    row = db.execute("SELECT rows,cols,data,config FROM two_view_geometries WHERE pair_id=?", (pid,)).fetchone()
    if row is None or row[0] == 0:
        return np.empty((0, 2), np.uint32), None
    matches = np.frombuffer(row[2], np.uint32).reshape(row[0], row[1]).copy()
    return matches if a < b else matches[:, ::-1], int(row[3])


def unambiguous_correspondences(pairings, references, images, points, existing_query_points, *, minimum_votes,
                               maximum_point_error=2.):
    votes = defaultdict(lambda: defaultdict(set))
    for name in references:
        for query_index, reference_index in pairings[name][0]:
            pid = int(images[name]["data"]["point"][reference_index])
            point = points.get(pid)
            if (pid < 0 or pid in existing_query_points or point is None or point["track_size"] < 3
                    or not 0 <= point["error"] <= maximum_point_error or not np.isfinite(point["xyz"]).all()):
                continue
            votes[int(query_index)][pid].add(name)
    candidates = []
    conflict_count = insufficient = 0
    for query_index, alternatives in votes.items():
        if len(alternatives) != 1:
            conflict_count += 1
            continue
        pid, refs = next(iter(alternatives.items()))
        if len(refs) < minimum_votes:
            insufficient += 1
            continue
        candidates.append((len(refs), query_index, pid, sorted(refs)))
    chosen, used = [], set()
    for count, query_index, pid, refs in sorted(candidates, key=lambda row: (-row[0], row[1])):
        if pid in used:
            continue
        used.add(pid)
        chosen.append(dict(query_index=query_index, point3D_id=pid, support_count=count, references=refs))
    return chosen, dict(query_features_with_eligible_votes=len(votes), conflicting_query_features_rejected=conflict_count,
                        insufficient_vote_features=insufficient, accepted=len(chosen),
                        duplicate_point_ids_removed=len(candidates)-len(chosen), minimum_reference_votes=minimum_votes)


def coverage(xy, camera):
    if len(xy) == 0:
        return dict(count=0, normalized_span=None, convex_hull_image_fraction=None, grid_8x4_cells=0)
    grid = np.minimum((xy / [camera.width, camera.height] * [8, 4]).astype(int), [7, 3])
    return dict(count=len(xy), normalized_span=(np.ptp(xy, axis=0)/[camera.width, camera.height]).tolist(),
                convex_hull_image_fraction=float(cv2.contourArea(cv2.convexHull(xy.astype("f"))))/(camera.width*camera.height)
                if len(xy) >= 3 else 0., grid_8x4_cells=len(set(map(tuple, grid))))


def evaluation(pose, xy, xyz, camera):
    if len(xy) == 0:
        return dict(correspondences=0)
    xyz_camera = pose * xyz
    predicted = camera.img_from_cam(xyz_camera)
    errors = np.linalg.norm(predicted - xy, axis=1)
    finite = np.isfinite(errors)
    positive = xyz_camera[:, 2] > 0
    good = finite & positive & (errors <= 3.)
    return dict(correspondences=len(xy), positive_depth=int(positive.sum()),
                positive_depth_fraction=float(positive.mean()), finite_reprojections=int(finite.sum()),
                error_p50_p90_p95_max_px=np.percentile(errors[finite], [50, 90, 95, 100]).tolist() if finite.any() else None,
                positive_and_error_le_3px=int(good.sum()), coverage=coverage(xy[good], camera))


def main():
    start = time.monotonic()
    cv2.setNumThreads(1)
    pc.logging.minloglevel = int(pc.logging.WARNING)
    marker = MODEL.parent.parent / "solve.json"
    if not marker.exists():
        raise RuntimeError("Anchored candidate has not completed")
    images = read_selected_images(MODEL / "images.bin", {QUERY, *FIT_REFS, *CROSS_REFS})
    camera = read_camera(MODEL / "cameras.bin")
    with sqlite3.connect((STAGE / "database.db").as_uri()+"?mode=ro", uri=True, timeout=3) as db:
        ids = {name: ident for ident, name in db.execute("SELECT image_id,name FROM images")}
        n, columns, blob = db.execute("SELECT rows,cols,data FROM keypoints WHERE image_id=?", (ids[QUERY],)).fetchone()
        xy_all = np.frombuffer(blob, np.float32).reshape(n, columns)[:, :2].astype(float)
        if not np.allclose(xy_all, images[QUERY]["data"]["xy"], rtol=0, atol=1e-5):
            raise ValueError("Query database/model keypoint indices do not agree")
        pairings = {name: read_matches(db, ids, QUERY, name) for name in [*FIT_REFS, *CROSS_REFS]}
    needed = {int(images[name]["data"]["point"][j]) for name, (pairs, _) in pairings.items() for _, j in pairs}
    needed.discard(-1)
    points, scanned = read_selected_points(MODEL / "points3D.bin", needed)
    old_query_points = set(map(int, images[QUERY]["data"]["point"])) - {-1}
    chosen, selection = unambiguous_correspondences(pairings, FIT_REFS, images, points, old_query_points, minimum_votes=2)
    xy = np.array([xy_all[row["query_index"]] for row in chosen], dtype=float).reshape(-1, 2)
    xyz = np.array([points[row["point3D_id"]]["xyz"] for row in chosen], dtype=float).reshape(-1, 3)
    report = dict(query=QUERY, snapshot_utc=datetime.now(timezone.utc).isoformat(),
                  model=str(MODEL), fit_reference_images=FIT_REFS, cross_reference_images=CROSS_REFS,
                  camera=dict(model=camera.model_name, width=camera.width, height=camera.height, params=camera.params.tolist()),
                  reference_pairs={name: dict(inliers=len(value[0]), configuration=value[1]) for name, value in pairings.items()},
                  selection=selection, existing_query_point_ids_excluded=len(old_query_points),
                  streamed_model_point_headers=scanned, retained_needed_points=len(points),
                  fitted_correspondences=chosen, input_coverage=coverage(xy, camera),
                  old_pose_evaluation=evaluation(images[QUERY]["pose"], xy, xyz, camera),
                  pose_written=False, database_modified=False,
                  limitations=["This is internal consistency with the anchored candidate's existing 3D points, not independent world-position accuracy.",
                               "All videos are mapping inputs; unused cross-reference correspondences are not a held-out video evaluation.",
                               "References may share the candidate's broader distortion; a locally successful fit does not validate the full map."])
    if len(chosen) < 30:
        report.update(fit_returned=False, reason="insufficient_unambiguous_multiview_correspondences")
    else:
        estimation = pc.AbsolutePoseEstimationOptions()
        estimation.estimate_focal_length = False
        estimation.ransac.max_error = 3.
        estimation.ransac.min_num_trials = 50
        estimation.ransac.max_num_trials = 2000
        estimation.ransac.random_seed = 71
        estimation.ransac.num_threads = 1
        refinement = pc.AbsolutePoseRefinementOptions()
        refinement.refine_focal_length = refinement.refine_extra_params = False
        refinement.max_num_iterations = 50
        result = pc.estimate_and_refine_absolute_pose(xy, xyz, camera, estimation, refinement)
        report["fit_returned"] = result is not None
        if result is not None:
            pose = result["cam_from_world"]
            mask = np.asarray(result["inlier_mask"], bool)
            center = pose.inverse().translation
            report.update(pnp_inliers=int(mask.sum()), fitted_pose_matrix=pose.matrix().tolist(),
                          fitted_center=center.tolist(), old_center=images[QUERY]["pose"].inverse().translation.tolist(),
                          center_change_from_old=float(np.linalg.norm(center-images[QUERY]["pose"].inverse().translation)),
                          center_distances_to_references={name: float(np.linalg.norm(center-images[name]["pose"].inverse().translation))
                                                          for name in FIT_REFS+CROSS_REFS},
                          fitted_evaluation=evaluation(pose, xy, xyz, camera),
                          ransac_inlier_evaluation=evaluation(pose, xy[mask], xyz[mask], camera))
            fit_points = {row["point3D_id"] for row in chosen}
            fit_query_indices = {row["query_index"] for row in chosen}
            cross_results = []
            for name in CROSS_REFS:
                cross, stats = unambiguous_correspondences(pairings, [name], images, points, old_query_points, minimum_votes=1)
                subsets = {"all_available": cross,
                           "different_query_feature_and_point_id": [row for row in cross if row["query_index"] not in fit_query_indices and row["point3D_id"] not in fit_points]}
                entry = dict(reference=name, selection=stats, evaluations={})
                for label, subset in subsets.items():
                    cx = np.array([xy_all[row["query_index"]] for row in subset], float).reshape(-1, 2)
                    cp = np.array([points[row["point3D_id"]]["xyz"] for row in subset], float).reshape(-1, 3)
                    entry["evaluations"][label] = dict(old_pose=evaluation(images[QUERY]["pose"], cx, cp, camera),
                                                        fitted_pose=evaluation(pose, cx, cp, camera))
                cross_results.append(entry)
            report["cross_reference_checks_not_used_for_pose_fitting"] = cross_results
        else:
            report["reason"] = "ransac_pose_estimation_returned_none"
    report["elapsed_s"] = time.monotonic()-start
    OUTPUT.write_text(json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")
    print(json.dumps({key: report.get(key) for key in ("fit_returned", "reason", "selection", "pnp_inliers",
                     "center_change_from_old", "center_distances_to_references", "ransac_inlier_evaluation", "elapsed_s")}, indent=2), flush=True)
    print(OUTPUT, flush=True)


if __name__ == "__main__":
    main()
