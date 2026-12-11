"""Bounded read-only PnP proposals near the anchored candidate's severe jumps.

References are selected by source time and 3D-observation count, never by the
query's old position. No model is loaded wholesale, repaired, or published.
"""
import os
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
from collections import defaultdict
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
    ROOT, STAGE, MODEL, read_camera, read_selected_images, read_selected_points,
    read_matches, unambiguous_correspondences, coverage, evaluation,
)

AUDIT = ROOT / "results/all_videos_20261203/anchored/audit.json"
OUTPUT = ROOT / "results/all_videos_20261203/jump_neighborhood_pnp_proposals.json"


def select_queries(audit, records):
    groups = defaultdict(list)
    for row in records:
        groups[row["source"]].append(row)
    for rows in groups.values():
        rows.sort(key=lambda row: float(row["time"]))
    endpoints, neighbors, edges = [], [], []
    for source, info in audit["sources"].items():
        rows = groups[source]
        positions = {row["name"]: i for i, row in enumerate(rows)}
        for edge in info["segments"]:
            if "severe_jump" not in edge["flags"]:
                continue
            edges.append(dict(source=source, **edge))
            for name in (edge["a"], edge["b"]):
                if name not in endpoints:
                    endpoints.append(name)
                index = positions[name]
                for j in (index - 1, index + 1):
                    if 0 <= j < len(rows) and rows[j]["name"] not in neighbors:
                        neighbors.append(rows[j]["name"])
    queries = (endpoints + [name for name in neighbors if name not in endpoints])[:45]
    return queries, endpoints, edges, groups


def main():
    started = time.monotonic()
    cv2.setNumThreads(1)
    pc.logging.minloglevel = int(pc.logging.WARNING)
    if not (MODEL.parent.parent / "solve.json").exists():
        raise RuntimeError("The anchored model must be closed and marked complete")
    audit = json.loads(AUDIT.read_text(encoding="utf-8"))
    with (STAGE / "frames.csv").open(encoding="utf-8-sig", newline="") as stream:
        records = list(csv.DictReader(stream))
    meta = {row["name"]: row for row in records}
    registered = {pose["name"] for source in audit["sources"].values() for pose in source["poses"]}
    queries, endpoints, edges, groups = select_queries(audit, records)
    pools, direct_neighbors = {}, {}
    for query in queries:
        rows = groups[meta[query]["source"]]
        i = next(i for i, row in enumerate(rows) if row["name"] == query)
        stamp = float(meta[query]["time"])
        pools[query] = [row["name"] for row in rows[max(0, i-8):i+9]
                        if row["name"] != query and row["name"] in registered
                        and abs(float(row["time"])-stamp) <= 4.]
        direct_neighbors[query] = {label: rows[j]["name"] if 0 <= j < len(rows) else None
                                    for label, j in (("before", i-1), ("after", i+1))}
    with sqlite3.connect((STAGE / "database.db").as_uri()+"?mode=ro", uri=True, timeout=3) as db:
        ids = {name: ident for ident, name in db.execute("SELECT image_id,name FROM images")}
        names = {ident: name for name, ident in ids.items()}
        query_ids = {ids[name] for name in queries}
        cross_candidates = defaultdict(list)
        for pair_id, count, config in db.execute("SELECT pair_id,rows,config FROM two_view_geometries WHERE rows>=100"):
            a, b = pair_id // 2147483647, pair_id % 2147483647
            for q, ref in ((a, b), (b, a)):
                if q not in query_ids:
                    continue
                query, reference = names[q], names[ref]
                if reference in registered and meta[query]["source"] != meta[reference]["source"]:
                    cross_candidates[query].append((count, reference, config))
        cross_refs = {}
        for query in queries:
            selected = []
            for count, name, config in sorted(cross_candidates[query], reverse=True):
                if any(meta[name]["source"] == meta[other]["source"] and
                       abs(float(meta[name]["time"])-float(meta[other]["time"])) < .6 for other in selected):
                    continue
                selected.append(name)
                if len(selected) == 3:
                    break
            cross_refs[query] = selected
        wanted_images = ({name for name in queries if name in registered}
                         | {name for refs in pools.values() for name in refs}
                         | {name for refs in cross_refs.values() for name in refs})
        images = read_selected_images(MODEL / "images.bin", wanted_images)
        references, pairings, query_xy = {}, {}, {}
        for query in queries:
            stamp = float(meta[query]["time"])
            eligible = [name for name in pools[query] if int((images[name]["data"]["point"] >= 0).sum()) >= 100]
            before = sorted((name for name in eligible if float(meta[name]["time"]) < stamp),
                            key=lambda name: abs(float(meta[name]["time"])-stamp))[:4]
            after = sorted((name for name in eligible if float(meta[name]["time"]) > stamp),
                           key=lambda name: abs(float(meta[name]["time"])-stamp))[:4]
            references[query] = before + after
            pairings[query] = {name: read_matches(db, ids, query, name)
                              for name in references[query] + cross_refs[query]}
            n, cols, blob = db.execute("SELECT rows,cols,data FROM keypoints WHERE image_id=?", (ids[query],)).fetchone()
            query_xy[query] = np.frombuffer(blob, np.float32).reshape(n, cols)[:, :2].astype(float)
            if query in images and not np.allclose(query_xy[query], images[query]["data"]["xy"], rtol=0, atol=1e-5):
                raise ValueError(f"Model/database feature identity mismatch: {query}")
    needed = {int(images[name]["data"]["point"][index])
              for query in queries for name, (matches, _) in pairings[query].items() for _, index in matches}
    needed.discard(-1)
    points, scanned = read_selected_points(MODEL / "points3D.bin", needed)
    camera = read_camera(MODEL / "cameras.bin")
    results, proposed_centers = [], {}
    for number, query in enumerate(queries, 1):
        result = dict(name=query, source=meta[query]["source"], time_s=float(meta[query]["time"]),
                      severe_segment_endpoint=query in endpoints, fit_returned=False,
                      references=[dict(name=name, time_s=float(meta[name]["time"]),
                                       registered_3d_observations=int((images[name]["data"]["point"] >= 0).sum()),
                                       verified_pair_inliers=len(pairings[query][name][0])) for name in references[query]],
                      cross_references_not_used_for_fitting=cross_refs[query])
        if time.monotonic()-started > 60:
            result["reason"] = "bounded_wall_time_budget_not_attempted"
            results.append(result)
            continue
        if query not in images:
            result["reason"] = "sampled_but_unregistered_query"
            results.append(result)
            continue
        old_points = set(map(int, images[query]["data"]["point"])) - {-1}
        chosen, selection = unambiguous_correspondences(pairings[query], references[query], images, points,
                                                        old_points, minimum_votes=2)
        result.update(selection=selection, original_3d_observations=len(old_points),
                      existing_query_point_ids_excluded=len(old_points),
                      original_center=images[query]["pose"].inverse().translation.tolist())
        xy = np.array([query_xy[query][row["query_index"]] for row in chosen], float).reshape(-1, 2)
        xyz = np.array([points[row["point3D_id"]]["xyz"] for row in chosen], float).reshape(-1, 3)
        result["input_coverage"] = coverage(xy, camera)
        result["original_pose_evaluation"] = evaluation(images[query]["pose"], xy, xyz, camera)
        if len(chosen) < 30:
            result["reason"] = "insufficient_novel_unambiguous_multireference_correspondences"
            results.append(result)
            continue
        estimation = pc.AbsolutePoseEstimationOptions()
        estimation.estimate_focal_length = False
        estimation.ransac.max_error = 3.
        estimation.ransac.min_num_trials = 50
        estimation.ransac.max_num_trials = 1500
        estimation.ransac.random_seed = 71
        estimation.ransac.num_threads = 1
        refinement = pc.AbsolutePoseRefinementOptions()
        refinement.refine_focal_length = refinement.refine_extra_params = False
        refinement.max_num_iterations = 50
        fit = pc.estimate_and_refine_absolute_pose(xy, xyz, camera, estimation, refinement)
        if fit is None or not np.isfinite(fit["cam_from_world"].matrix()).all():
            result["reason"] = "ransac_failed_or_nonfinite_pose"
            results.append(result)
            continue
        pose = fit["cam_from_world"]
        mask = np.asarray(fit["inlier_mask"], bool)
        center = pose.inverse().translation
        proposed_centers[query] = center
        result.update(fit_returned=True, pnp_inliers=int(mask.sum()),
                      proposed_center=center.tolist(), proposed_pose_matrix=pose.matrix().tolist(),
                      center_change=float(np.linalg.norm(center-images[query]["pose"].inverse().translation)),
                      fitted_evaluation=evaluation(pose, xy, xyz, camera),
                      ransac_inlier_evaluation=evaluation(pose, xy[mask], xyz[mask], camera))
        result["immediate_neighbor_distances"] = {}
        for label, name in direct_neighbors[query].items():
            item = dict(name=name, registered=name in images)
            if name in images:
                target = images[name]["pose"].inverse().translation
                item.update(time_s=float(meta[name]["time"]),
                            original_distance=float(np.linalg.norm(images[query]["pose"].inverse().translation-target)),
                            proposed_to_original_neighbor_distance=float(np.linalg.norm(center-target)))
            result["immediate_neighbor_distances"][label] = item
        fit_ids = {row["point3D_id"] for row in chosen}
        fit_indices = {row["query_index"] for row in chosen}
        result["cross_reference_checks"] = []
        for name in cross_refs[query]:
            cross, stats = unambiguous_correspondences(pairings[query], [name], images, points, old_points, minimum_votes=1)
            novel = [row for row in cross if row["point3D_id"] not in fit_ids and row["query_index"] not in fit_indices]
            item = dict(name=name, source=meta[name]["source"], time_s=float(meta[name]["time"]), selection=stats,
                        verified_pair_inliers=len(pairings[query][name][0]), subsets={})
            for label, subset in (("all_available", cross), ("different_query_feature_and_point_id", novel)):
                cx = np.array([query_xy[query][row["query_index"]] for row in subset], float).reshape(-1, 2)
                cp = np.array([points[row["point3D_id"]]["xyz"] for row in subset], float).reshape(-1, 3)
                item["subsets"][label] = dict(original_pose=evaluation(images[query]["pose"], cx, cp, camera),
                                                proposed_pose=evaluation(pose, cx, cp, camera))
            result["cross_reference_checks"].append(item)
        results.append(result)
        print(f"[probe] {number}/{len(queries)} {query}: {len(chosen)} correspondences, {int(mask.sum())} PnP inliers, center delta {result['center_change']:.4f}", flush=True)
    edge_proposals = []
    for edge in edges:
        a, b = edge["a"], edge["b"]
        ca, cb = images[a]["pose"].inverse().translation, images[b]["pose"].inverse().translation
        proposal = dict(source=edge["source"], a=a, b=b, time_a=edge["time_a"], time_b=edge["time_b"],
                        original_distance=float(np.linalg.norm(ca-cb)))
        if a in proposed_centers:
            proposal["only_a_proposed_distance"] = float(np.linalg.norm(proposed_centers[a]-cb))
        if b in proposed_centers:
            proposal["only_b_proposed_distance"] = float(np.linalg.norm(ca-proposed_centers[b]))
        if a in proposed_centers and b in proposed_centers:
            proposal["both_independently_proposed_distance"] = float(np.linalg.norm(proposed_centers[a]-proposed_centers[b]))
        edge_proposals.append(proposal)
    report = dict(snapshot_utc=datetime.now(timezone.utc).isoformat(), model=str(MODEL), input_audit=str(AUDIT),
                  input_model_hashes=audit.get("inputs", {}).get("model_file_sha256"),
                  query_count=len(queries), severe_endpoint_count=len(endpoints), fit_returned_count=sum(r["fit_returned"] for r in results),
                  images_streamed_and_retained=len(images), point_headers_scanned_once=scanned, needed_points_retained=len(points),
                  reference_policy="At most four earlier and four later registered same-source frames, within eight sampled frames and four seconds, each with >=100 3D observations. No query-pose distance selection.",
                  correspondence_policy="Existing query point IDs excluded; >=2 references must agree on the same point ID; conflicting query features rejected; point IDs unique; stored point error<=2px and track length>=3.",
                  compute_policy="One image-array pass, one point-coordinate pass, single-thread PnP, <=45 queries, 60 second wall budget; no full Reconstruction.",
                  proposal_only=True, model_modified=False, database_modified=False,
                  limitations=["No ground truth, interpolation, trajectory snapping, or correction was applied.",
                               "All sources are training data. Cross-reference checks are additional internal consistency checks, not held-out video validation.",
                               "Too few novel correspondences does not prove insufficient scene texture or that the existing pose is wrong.",
                               "References can share an internally distorted branch. Strong PnP support does not certify physical map accuracy.",
                               "All proposal matrices are diagnostic; a returned fit is not an automatic acceptance gate."],
                  queries=results, severe_edges=edge_proposals, elapsed_s=time.monotonic()-started)
    OUTPUT.write_text(json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")
    print(json.dumps({key: report[key] for key in ("query_count", "fit_returned_count", "images_streamed_and_retained", "needed_points_retained", "elapsed_s")}), flush=True)
    print(OUTPUT, flush=True)


if __name__ == "__main__":
    main()
