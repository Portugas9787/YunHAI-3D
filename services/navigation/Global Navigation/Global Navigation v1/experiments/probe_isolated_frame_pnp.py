"""Diagnostic-only streamed PnP for a selected model, source and sample time.

The caller must identify a closed candidate model. File stats are checked again
after reading. No pose, reconstruction, feature database or map is written.
"""
import os
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
import argparse
import csv
from datetime import datetime, timezone
import json
from pathlib import Path
import sqlite3
import time

import cv2
import numpy as np
import pycolmap as pc

from probe_single_frame_pnp_20261203 import (
    ROOT, STAGE, read_camera, read_selected_images, read_selected_points, read_matches,
    unambiguous_correspondences, coverage, evaluation,
)


def snapshot(model):
    return {path.name: dict(bytes=path.stat().st_size, mtime_ns=path.stat().st_mtime_ns)
            for path in sorted(model.glob("*.bin"))}


def run(args):
    started = time.monotonic()
    model, stage = args.model.resolve(), args.stage.resolve()
    signature = snapshot(model)
    if not {"cameras.bin", "images.bin", "points3D.bin"} <= set(signature):
        raise ValueError("Missing model files")
    with (stage / "frames.csv").open(encoding="utf-8-sig", newline="") as handle:
        records = list(csv.DictReader(handle))
    meta = {row["name"]: row for row in records}
    source_rows = sorted((row for row in records if row["source"] == args.source), key=lambda row: float(row["time"]))
    if not source_rows:
        raise ValueError(f"Unknown mapping source: {args.source}")
    index = min(range(len(source_rows)), key=lambda i: abs(float(source_rows[i]["time"])-args.time))
    row = source_rows[index]
    query, stamp = row["name"], float(row["time"])
    if abs(stamp-args.time) > args.maximum_time_difference:
        raise ValueError("Nearest sampled frame is too far from the requested time")
    local_pool = [entry["name"] for entry in source_rows[max(0, index-12):index+13]
                  if entry["name"] != query and abs(float(entry["time"])-stamp) <= args.window_seconds]
    neighbors = {label: source_rows[i]["name"] if 0 <= i < len(source_rows) else None
                 for label, i in (("before", index-1), ("after", index+1))}
    with sqlite3.connect((stage / "database.db").as_uri()+"?mode=ro", uri=True, timeout=3) as db:
        ids = {name: ident for ident, name in db.execute("SELECT image_id,name FROM images")}
        names = {ident: name for name, ident in ids.items()}
        cross_candidates = []
        qid = ids[query]
        for pair_id, count in db.execute("SELECT pair_id,rows FROM two_view_geometries WHERE rows>=?", (args.cross_minimum_inliers,)):
            a, b = pair_id // 2147483647, pair_id % 2147483647
            if qid not in (a, b):
                continue
            name = names[b if a == qid else a]
            if name in meta and meta[name]["source"] != args.source:
                cross_candidates.append((count, name))
        cross_pool = []
        for count, name in sorted(cross_candidates, reverse=True):
            if any(meta[name]["source"] == meta[other]["source"] and
                   abs(float(meta[name]["time"])-float(meta[other]["time"])) < .4 for other in cross_pool):
                continue
            cross_pool.append(name)
            if len(cross_pool) == 8:
                break
        images = read_selected_images(model / "images.bin", {query, *local_pool, *cross_pool}, require_all=False)
        if query not in images:
            return dict(query=query, source=args.source, time_s=stamp, model=str(model), fit_returned=False,
                        reason="sampled_query_is_unregistered", pose_written=False)
        eligible = [name for name in local_pool if name in images and
                    int((images[name]["data"]["point"] >= 0).sum()) >= args.minimum_reference_points]
        references = []
        for earlier in (True, False):
            choices = [name for name in eligible if (float(meta[name]["time"]) < stamp) == earlier]
            references += sorted(choices, key=lambda name: abs(float(meta[name]["time"])-stamp))[:args.references_per_side]
        cross_refs = [name for name in cross_pool if name in images][:4]
        pairing_names = set(references) | set(cross_refs) | {name for name in neighbors.values() if name in images}
        pairings = {name: read_matches(db, ids, query, name) for name in pairing_names}
        n, columns, blob = db.execute("SELECT rows,cols,data FROM keypoints WHERE image_id=?", (qid,)).fetchone()
        xy_all = np.frombuffer(blob, np.float32).reshape(n, columns)[:, :2].astype(float)
        if not np.allclose(xy_all, images[query]["data"]["xy"], rtol=0, atol=1e-5):
            raise ValueError("Database and model feature indices disagree")
    old_pose = images[query]["pose"]
    old_ids = set(map(int, images[query]["data"]["point"])) - {-1}
    report = dict(query=query, source=args.source, requested_time_s=args.time, actual_time_s=stamp,
                  model=str(model), stage=str(stage), model_file_stats=signature, original_center=old_pose.inverse().translation.tolist(),
                  keypoints=n, existing_query_3d_observations=int((images[query]["data"]["point"] >= 0).sum()),
                  existing_query_unique_point_ids=len(old_ids), fit_returned=False,
                  settings=dict(minimum_reference_points=args.minimum_reference_points, maximum_point_error=args.maximum_point_error,
                                minimum_correspondences=args.minimum_correspondences, window_seconds=args.window_seconds,
                                cross_minimum_inliers=args.cross_minimum_inliers, reference_votes=2),
                  fit_references=[dict(name=name, time_s=float(meta[name]["time"]),
                                       observations=int((images[name]["data"]["point"] >= 0).sum()),
                                       pair_inliers=len(pairings[name][0]), pair_configuration=pairings[name][1]) for name in references],
                  cross_references_not_used_for_fitting=cross_refs, neighbor_support={}, pose_written=False, database_modified=False,
                  limitations=["Consistency with this candidate's 3D structure, not independent position ground truth.",
                               "All recordings are mapping data. Unused cross-reference checks are internal checks, not a held-out video test.",
                               "Existing query point IDs are excluded. Too few novel correspondences does not prove absence of scene texture or overlap.",
                               "References are chosen by time and observation count; their own geometry can still be wrong. No smoothing or interpolation is applied."])
    for label, name in neighbors.items():
        item = dict(name=name, registered=name in images)
        if name in images:
            ids_other = set(map(int, images[name]["data"]["point"])) - {-1}
            item.update(time_s=float(meta[name]["time"]), observations=int((images[name]["data"]["point"] >= 0).sum()),
                        unique_point_ids=len(ids_other), shared_point_ids=len(old_ids & ids_other),
                        verified_inliers=len(pairings[name][0]), pair_configuration=pairings[name][1],
                        original_distance=float(np.linalg.norm(old_pose.inverse().translation-images[name]["pose"].inverse().translation)))
        report["neighbor_support"][label] = item
    if args.support_only:
        report["reason"] = "support_only_no_pose_estimation_requested"
    else:
        needed = {int(images[name]["data"]["point"][j]) for name in references+cross_refs for _, j in pairings[name][0]}
        needed.discard(-1)
        points, scanned = read_selected_points(model / "points3D.bin", needed)
        camera = read_camera(model / "cameras.bin")
        chosen, selection = unambiguous_correspondences(pairings, references, images, points, old_ids,
                                                        minimum_votes=2, maximum_point_error=args.maximum_point_error)
        report.update(selection=selection, retained_needed_points=len(points), point_headers_scanned=scanned,
                      calibration=dict(model=camera.model_name, params=camera.params.tolist()))
        xy = np.array([xy_all[item["query_index"]] for item in chosen], float).reshape(-1, 2)
        xyz = np.array([points[item["point3D_id"]]["xyz"] for item in chosen], float).reshape(-1, 3)
        report["old_pose_evaluation"] = evaluation(old_pose, xy, xyz, camera)
        if len(chosen) < args.minimum_correspondences:
            report["reason"] = "insufficient_novel_multireference_correspondences_under_selected_policy"
        else:
            estimate = pc.AbsolutePoseEstimationOptions()
            estimate.estimate_focal_length = False
            estimate.ransac.max_error = 3.
            estimate.ransac.min_num_trials = 50
            estimate.ransac.max_num_trials = 2000
            estimate.ransac.random_seed = 71
            estimate.ransac.num_threads = 1
            refine = pc.AbsolutePoseRefinementOptions()
            refine.refine_focal_length = refine.refine_extra_params = False
            refine.max_num_iterations = 50
            result = pc.estimate_and_refine_absolute_pose(xy, xyz, camera, estimate, refine)
            if result is None:
                report["reason"] = "ransac_returned_none"
            else:
                pose, mask = result["cam_from_world"], np.asarray(result["inlier_mask"], bool)
                center = pose.inverse().translation
                report.update(fit_returned=True, pnp_inliers=int(mask.sum()), proposed_center=center.tolist(),
                              proposed_pose_matrix=pose.matrix().tolist(),
                              center_change=float(np.linalg.norm(center-old_pose.inverse().translation)),
                              fitted_evaluation=evaluation(pose, xy, xyz, camera),
                              ransac_inlier_evaluation=evaluation(pose, xy[mask], xyz[mask], camera))
                for label, name in neighbors.items():
                    if name in images:
                        report["neighbor_support"][label]["proposed_distance"] = float(np.linalg.norm(center-images[name]["pose"].inverse().translation))
                fit_ids, fit_indices = {row["point3D_id"] for row in chosen}, {row["query_index"] for row in chosen}
                report["unused_cross_reference_checks"] = []
                for name in cross_refs:
                    cross, stats = unambiguous_correspondences(pairings, [name], images, points, old_ids,
                                                                minimum_votes=1, maximum_point_error=args.maximum_point_error)
                    novel = [row for row in cross if row["point3D_id"] not in fit_ids and row["query_index"] not in fit_indices]
                    entry = dict(name=name, source=meta[name]["source"], time_s=float(meta[name]["time"]),
                                 verified_inliers=len(pairings[name][0]), selection=stats, evaluations={})
                    for label, subset in (("all_available", cross), ("new_query_feature_and_point_id", novel)):
                        cx = np.array([xy_all[row["query_index"]] for row in subset], float).reshape(-1, 2)
                        cp = np.array([points[row["point3D_id"]]["xyz"] for row in subset], float).reshape(-1, 3)
                        entry["evaluations"][label] = dict(old_pose=evaluation(old_pose, cx, cp, camera),
                                                            proposed_pose=evaluation(pose, cx, cp, camera))
                    report["unused_cross_reference_checks"].append(entry)
    if snapshot(model) != signature:
        raise RuntimeError("Candidate model changed while reading; discard this diagnostic and wait for the writer")
    report.update(model_file_stats_unchanged=True, snapshot_utc=datetime.now(timezone.utc).isoformat(),
                  elapsed_s=time.monotonic()-started)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--stage", type=Path, default=STAGE)
    parser.add_argument("--source", required=True)
    parser.add_argument("--time", type=float, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--support-only", action="store_true")
    parser.add_argument("--maximum-time-difference", type=float, default=.35)
    parser.add_argument("--window-seconds", type=float, default=4.)
    parser.add_argument("--references-per-side", type=int, choices=range(1, 5), default=4)
    parser.add_argument("--minimum-reference-points", type=int, default=50)
    parser.add_argument("--maximum-point-error", type=float, default=3.)
    parser.add_argument("--minimum-correspondences", type=int, default=30)
    parser.add_argument("--cross-minimum-inliers", type=int, default=24)
    args = parser.parse_args()
    if not args.output.resolve().is_relative_to((ROOT / "results").resolve()) or args.output.suffix.lower() != ".json":
        raise ValueError("Diagnostic output must be a JSON artifact under this project's results directory")
    cv2.setNumThreads(1)
    pc.logging.minloglevel = int(pc.logging.WARNING)
    try:
        report = run(args)
    except Exception as error:
        report = dict(model=str(args.model.resolve()), source=args.source, requested_time_s=args.time,
                      fit_returned=False, error_type=type(error).__name__, error=str(error),
                      pose_written=False, database_modified=False)
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")
        raise
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")
    print(json.dumps({key: report.get(key) for key in ("query", "actual_time_s", "fit_returned", "reason", "selection",
                     "pnp_inliers", "center_change", "neighbor_support", "elapsed_s")}, indent=2), flush=True)
    print(args.output, flush=True)


if __name__ == "__main__":
    main()
