"""Read a completed candidate and distinguish old camera motion from point drift.

This is an internal consistency audit, not metric or physical ground truth.
--record-environment writes only first-run provenance and loads no reconstruction.
"""
import argparse
from collections import Counter, defaultdict
import csv
from datetime import datetime, timezone
import hashlib
import heapq
import json
import os
from pathlib import Path
import platform
import sys

import numpy as np
import pycolmap as pc

ROOT = Path(__file__).resolve().parents[1]
STAGE = ROOT / ".cache/all_videos_20261203/reconstruction"
CANDIDATE = ROOT / ".cache/all_videos_20261203/candidates/anchored"
RESULTS = ROOT / "results/all_videos_20261203"


def save_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")
    temporary.replace(path)


def digest(path):
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def quantiles(values):
    raw = np.asarray(values, dtype=float)
    finite = raw[np.isfinite(raw)]
    return dict(count=int(raw.size), finite=int(finite.size),
                p0_p50_p90_p95_p99_p100=np.percentile(finite, [0, 50, 90, 95, 99, 100]).tolist()
                if finite.size else None)


def support_geometry(xyz, centers, *, sample_limit=12):
    """Deterministic bounded ray-angle estimate; sampled maxima are lower bounds."""
    xyz = np.asarray(xyz, dtype=float)
    centers = np.asarray(centers, dtype=float).reshape(-1, 3)
    if not np.isfinite(xyz).all() or not np.isfinite(centers).all() or len(centers) == 0:
        return dict(views=len(centers), sampled_views=0, median_depth=None,
                    sampled_max_baseline=None, sampled_max_ray_angle_deg=None,
                    sampled_baseline_over_median_depth=None)
    depth = np.linalg.norm(centers - xyz, axis=1)
    indices = np.unique(np.linspace(0, len(centers) - 1, min(sample_limit, len(centers)), dtype=int))
    chosen = centers[indices]
    rays = chosen - xyz
    norm = np.linalg.norm(rays, axis=1)
    rays = rays[norm > 1e-12] / norm[norm > 1e-12, None]
    angle = (float(np.degrees(np.arccos(np.clip(np.min(rays @ rays.T), -1., 1.))))
             if len(rays) >= 2 else None)
    baseline = float(np.max(np.linalg.norm(chosen[:, None] - chosen[None, :], axis=2)))
    median_depth = float(np.median(depth))
    return dict(views=len(centers), sampled_views=len(chosen), median_depth=median_depth,
                sampled_max_baseline=baseline, sampled_max_ray_angle_deg=angle,
                sampled_baseline_over_median_depth=baseline / median_depth if median_depth > 1e-12 else None)


def observations(point, image_names):
    return {(image_names[element.image_id], int(element.point2D_idx))
            for element in point.track.elements if element.image_id in image_names}


def angle_group(value):
    if value is None:
        return "unknown_or_fewer_than_two_nonzero_rays"
    if value < 1:
        return "sampled_angle_below_1_degree"
    if value < 3:
        return "sampled_angle_1_to_3_degrees"
    return "sampled_angle_at_least_3_degrees"


def audit_models(anchor, candidate, source_by_name=None):
    source_by_name = source_by_name or {}
    old = {im.name: im for im in anchor.images.values() if im.has_pose}
    new = {im.name: im for im in candidate.images.values() if im.has_pose}
    common_names = sorted(old.keys() & new.keys())
    old_names_by_id = {im.image_id: name for name, im in old.items()}
    candidate_old_names = {new[name].image_id: name for name in common_names}
    old_centers = {im.image_id: np.asarray(im.projection_center()) for im in old.values()}
    centers = np.array(list(old_centers.values()))
    extent = float(np.linalg.norm(np.ptp(centers, axis=0))) if len(centers) else 0.
    pose_deltas, center_deltas, camera_records = [], [], []
    for name in common_names:
        before, after = old[name], new[name]
        matrix_delta = float(np.max(np.abs(before.cam_from_world().matrix() - after.cam_from_world().matrix())))
        center_delta = float(np.linalg.norm(before.projection_center() - after.projection_center()))
        pose_deltas.append(matrix_delta)
        center_deltas.append(center_delta)
        camera_records.append(dict(name=name, old_image_id=before.image_id, candidate_image_id=after.image_id,
                                   matrix_max_abs_change=matrix_delta, center_change=center_delta))
    camera_records.sort(key=lambda row: row["matrix_max_abs_change"], reverse=True)
    common_ids = set(anchor.points3D) & set(candidate.points3D)
    fields = ("xyz_change", "old_error_px", "candidate_error_px", "old_track_observations",
              "candidate_track_observations", "candidate_old_camera_observations", "retained_old_observations",
              "old_recording_count", "old_median_depth", "depth_over_anchor_extent",
              "old_sampled_ray_angle_deg", "old_sampled_baseline_over_depth")
    values = {name: [] for name in fields}
    groups = defaultdict(list)
    no_shared_observations, rejected_nonfinite = [], []
    largest = []
    for pid in common_ids:
        before, after = anchor.point3D(pid), candidate.point3D(pid)
        original_observations = observations(before, old_names_by_id)
        remaining_observations = observations(after, candidate_old_names)
        shared = original_observations & remaining_observations
        if not shared:
            # A recycled or radically merged ID is not sufficient identity evidence.
            no_shared_observations.append(int(pid))
            continue
        xyz_before, xyz_after = np.asarray(before.xyz), np.asarray(after.xyz)
        if not np.isfinite(xyz_before).all() or not np.isfinite(xyz_after).all():
            rejected_nonfinite.append(int(pid))
            continue
        observer_ids = sorted({e.image_id for e in before.track.elements if e.image_id in old_centers})
        geom = support_geometry(xyz_before, [old_centers[i] for i in observer_ids])
        shift = float(np.linalg.norm(xyz_after - xyz_before))
        old_error = float(before.error) if np.isfinite(before.error) and before.error >= 0 else None
        new_error = float(after.error) if np.isfinite(after.error) and after.error >= 0 else None
        source_count = len({source_by_name.get(name, "unknown") for name, _ in original_observations})
        row = dict(point3D_id=int(pid), xyz_change=shift, old_xyz=xyz_before.tolist(), candidate_xyz=xyz_after.tolist(),
                   old_error_px=old_error, candidate_error_px=new_error,
                   old_track_observations=before.track.length(), candidate_track_observations=after.track.length(),
                   candidate_old_camera_observations=len(remaining_observations), retained_old_observations=len(shared),
                   old_recording_count=source_count, old_median_depth=geom["median_depth"],
                   depth_over_anchor_extent=geom["median_depth"] / extent if extent and geom["median_depth"] is not None else None,
                   old_sampled_ray_angle_deg=geom["sampled_max_ray_angle_deg"],
                   old_sampled_baseline_over_depth=geom["sampled_baseline_over_median_depth"],
                   old_sampled_views=geom["sampled_views"], old_reference_views=geom["views"])
        for field in fields:
            values[field].append(np.nan if row[field] is None else row[field])
        groups[angle_group(row["old_sampled_ray_angle_deg"])].append(shift)
        entry = (shift, int(pid), row)
        if len(largest) < 100:
            heapq.heappush(largest, entry)
        elif entry[:2] > largest[0][:2]:
            heapq.heapreplace(largest, entry)
    camera_intrinsics = []
    for camera_id, camera in anchor.cameras.items():
        other = candidate.camera(camera_id) if camera_id in candidate.cameras else None
        compatible = other is not None and camera.model == other.model and camera.params.shape == other.params.shape
        camera_intrinsics.append(dict(camera_id=camera_id, present=other is not None,
                                      same_model_and_parameter_shape=compatible,
                                      maximum_parameter_change=float(np.max(np.abs(camera.params-other.params))) if compatible else None))
    return dict(
        limitation="Internal consistency in monocular arbitrary units, not physical calibration, absolute accuracy, or traversability ground truth. No alignment is fitted to conceal coordinate changes.",
        interpretation="Compare old camera motion and original landmark displacement separately. Unchanged camera poses do not prove unchanged or correct scene structure. Concentration of drift among small-angle/far points is suggestive conditioning evidence, not proof of its cause.",
        angle_method="At most 12 deterministically sampled old observing cameras per point; maximum ray angle and baseline are sampled lower bounds. Angle groups are descriptive, not acceptance thresholds.",
        point_identity_policy="Common point ID plus at least one identical old (image name, feature index) observation; merged tracks may change a point's represented support.",
        old_camera_count=len(old), common_old_camera_count=len(common_names),
        missing_old_camera_names=sorted(old.keys()-new.keys()),
        old_camera_matrix_change=quantiles(pose_deltas), old_camera_center_change=quantiles(center_deltas),
        largest_camera_changes=camera_records[:30], intrinsics=camera_intrinsics,
        anchor_camera_extent_diagonal=extent, original_points=anchor.num_points3D(),
        common_point_ids=len(common_ids), original_ids_absent_from_candidate=anchor.num_points3D()-len(common_ids),
        comparable_original_points=len(values["xyz_change"]),
        common_ids_without_shared_original_observations=dict(count=len(no_shared_observations), first_100=no_shared_observations[:100]),
        nonfinite_common_points=dict(count=len(rejected_nonfinite), first_100=rejected_nonfinite[:100]),
        original_point_statistics={name: quantiles(data) for name, data in values.items()},
        displacement_by_old_sampled_ray_angle={name: quantiles(data) for name, data in groups.items()},
        largest_original_point_changes=[entry[2] for entry in sorted(largest, reverse=True)],
        runtime_published=False, independent_accuracy_validation=False)


def record_environment():
    path = RESULTS / "run_environment.json"
    if path.exists():
        raise FileExistsError(f"First-run provenance already exists; not replacing {path}")
    matching = pc.FeatureMatchingOptions()
    matching.num_threads = min(6, os.cpu_count() or 1)
    matching.use_gpu = False
    pairing = pc.ImportedPairingOptions()
    pairing.block_size = 128
    geometry = pc.TwoViewGeometryOptions()
    geometry.ransac.max_error = 3.
    geometry.ransac.max_num_trials = 1800
    geometry.ransac.random_seed = 13
    scripts = [ROOT / name for name in (
        "experiments/build_all_videos_20261203.py", "experiments/audit_anchor_calibration_20261203.py",
        "experiments/audit_anchor_changes_20261203.py", "experiments/prepare_new_sources_20261203.py",
        "app/builder/multi_geometry.py", "app/builder/trajectory_quality.py")]
    report = dict(recorded_utc=datetime.now(timezone.utc).isoformat(), python=sys.version,
                  executable=sys.executable, platform=platform.platform(), pycolmap=pc.__version__, numpy=np.__version__,
                  script_sha256={str(p.relative_to(ROOT)): digest(p) for p in scripts},
                  matching_call="builder.multi_geometry._match -> pc.match_image_pairs(device=pc.Device.cpu)",
                  feature_matching_options=matching.todict(), imported_pairing_options=pairing.todict(),
                  two_view_geometry_options=geometry.todict(),
                  match_list_path_policy="Per-batch reconstruction/match_batches/NNNN.txt; block_size=128, outer batch_size=2000",
                  stage_inputs_sha256=digest(STAGE / "inputs.json") if (STAGE / "inputs.json").exists() else None,
                  scope="Observed on-disk script hashes and installed option defaults recorded during the first matching run. No live process memory was inspected; this is not a claim to hash interpreter-loaded code. Existing stage markers are unchanged.")
    # Pycolmap enums and path-like defaults are normalized for the JSON artifact.
    save_json(path, json.loads(json.dumps(report, default=str)))
    print(path, flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--anchor", type=Path, default=STAGE / "anchor/sparse/0")
    parser.add_argument("--candidate", type=Path, default=CANDIDATE / "sparse/0")
    parser.add_argument("--manifest", type=Path, default=STAGE / "frames.csv")
    parser.add_argument("--output", type=Path, default=RESULTS / "anchor_changes.json")
    parser.add_argument("--record-environment", action="store_true")
    args = parser.parse_args()
    if args.record_environment:
        record_environment()
        return
    completion = args.candidate.parent.parent / "solve.json"
    if not completion.is_file():
        raise RuntimeError(f"Candidate is not marked complete; refusing to read a model being written: {completion}")
    marker = json.loads(completion.read_text(encoding="utf-8"))
    if Path(marker.get("candidate_directory", "")).resolve() != args.candidate.resolve():
        raise ValueError("Completion marker does not identify the requested candidate directory")
    before = digest(completion)
    with args.manifest.open(encoding="utf-8-sig", newline="") as handle:
        sources = {row["name"]: row["source"] for row in csv.DictReader(handle)}
    anchor, candidate = pc.Reconstruction(args.anchor), pc.Reconstruction(args.candidate)
    report = audit_models(anchor, candidate, sources)
    if digest(completion) != before:
        raise RuntimeError("Candidate completion marker changed while auditing")
    report.update(anchor=str(args.anchor.resolve()), candidate=str(args.candidate.resolve()),
                  completion_marker_sha256=before, manifest_sha256=digest(args.manifest))
    save_json(args.output, report)
    print(json.dumps({key: report[key] for key in ("common_old_camera_count", "old_camera_center_change",
                     "comparable_original_points", "displacement_by_old_sampled_ray_angle")}, indent=2), flush=True)
    print(args.output, flush=True)


if __name__ == "__main__":
    main()
