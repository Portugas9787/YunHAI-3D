"""Stage the reviewed joint model without changing the default map.

After quality review, run successive --through prepare, freeze, assets stages.
Optional --quarantines FILE is a JSON list of {source,start_s,end_s,reason};
source must be route_sample1.mp4 or route_sample2.mp4. The default is [].
No interval is inferred, and route_sample2 is always training data.
"""
import argparse
import csv
import hashlib
import json
import math
from pathlib import Path
import shutil
import sqlite3
import sys

ROOT = Path(__file__).resolve().parent
WORKSPACE = ROOT.parents[4]
BASE = WORKSPACE / "maps/all_recordings_tv_pillar_v7"
RAW = ROOT / ".cache/anchor_route_samples/reconstruction"
STAGE = ROOT / ".cache/anchor_joint_publication/reconstruction"
OUTPUT = ROOT / "map/anchor_route_samples"
NEW_SOURCES = ("route_sample1.mp4", "route_sample2.mp4")
sys.path.insert(0, str(ROOT / "app"))


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def read_rows(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def validate_quarantines(value):
    if not isinstance(value, list):
        raise ValueError("Quarantines must be an explicit JSON list")
    result = []
    for item in value:
        if not isinstance(item, dict) or set(item) != {"source", "start_s", "end_s", "reason"}:
            raise ValueError("Each quarantine requires source, start_s, end_s, reason only")
        if item["source"] not in NEW_SOURCES:
            raise ValueError("Only the two new training sources may be quarantined; retain all old cameras")
        if not isinstance(item["reason"], str) or not item["reason"].strip():
            raise ValueError("Each quarantine needs an explicit review reason")
        if any(isinstance(item[key], bool) or not isinstance(item[key], (int, float))
               for key in ("start_s", "end_s")):
            raise ValueError("Quarantine times must be finite numbers")
        start, end = float(item["start_s"]), float(item["end_s"])
        if not math.isfinite(start) or not math.isfinite(end) or not 0 <= start < end:
            raise ValueError("Quarantine requires finite 0 <= start_s < end_s")
        result.append(dict(source=item["source"], start_s=start, end_s=end, reason=item["reason"].strip()))
    result.sort(key=lambda q: (NEW_SOURCES.index(q["source"]), q["start_s"]))
    for left, right in zip(result, result[1:]):
        if left["source"] == right["source"] and right["start_s"] <= left["end_s"]:
            raise ValueError("Overlapping quarantine intervals require an explicit consolidated review")
    return result


def tuples(records):
    return [(r["name"], int(r["frame"]), float(r["time"]), r["source"], int(r["source_id"]))
            for r in records]


def missing_intervals(records, registered):
    """Describe consecutive absent samples; these are not gap exemptions."""
    intervals, current = [], None
    for row in records:
        if row["name"] in registered:
            current = None
            continue
        source, stamp = row["source"], float(row["time"])
        if current is None or current["source"] != source:
            current = dict(source=source, start_s=stamp, end_s=stamp, sampled_views=0)
            intervals.append(current)
        current["end_s"] = stamp
        current["sampled_views"] += 1
    return intervals


def check_poses(raw, rec, anchor, records, quarantines):
    import numpy as np

    old = {im.name: im for im in anchor.images.values() if im.has_pose}
    before = {im.name: im for im in raw.images.values() if im.has_pose}
    after = {im.name: im for im in rec.images.values() if im.has_pose}
    rows_by_name = {row["name"]: row for row in records}
    excluded = {r["name"] for r in records for q in quarantines if r["source"] == q["source"]
                and q["start_s"] <= float(r["time"]) <= q["end_s"]}
    if set(after) != set(before) - excluded:
        raise ValueError("Curation removed or introduced views outside the explicit quarantine list")
    old_names = {name for name in after if rows_by_name[name]["source"] not in NEW_SOURCES}
    if len(old) != 3141 or old_names != set(old):
        raise ValueError("Publication must retain exactly the approved 3141 old cameras")
    old_change = max(float(np.abs(after[name].cam_from_world().matrix() - im.cam_from_world().matrix()).max())
                     for name, im in old.items())
    retained_change = max(float(np.abs(im.cam_from_world().matrix() - before[name].cam_from_world().matrix()).max())
                          for name, im in after.items())
    if old_change > 1e-10 or retained_change > 1e-12:
        raise ValueError("Publication unexpectedly moved an old or retained raw camera")
    for camera_id, camera in rec.cameras.items():
        if not np.array_equal(camera.params, raw.camera(camera_id).params):
            raise ValueError("Publication changed camera intrinsics")
    return old_change, retained_change


def require_quality(rec, records, quarantines):
    from builder import multi_geometry as geometry
    from builder.trajectory_quality import trajectory_diagnostics, require_continuous_trajectory

    quality = trajectory_diagnostics(rec, tuples(records))
    require_continuous_trajectory(quality)
    registered = {im.name for im in rec.images.values() if im.has_pose}
    primary = [row for row in records if row["source"] == NEW_SOURCES[0]]
    declarations = [(q["start_s"], q["end_s"]) for q in quarantines if q["source"] == NEW_SOURCES[0]]
    gap, accepted = geometry._check_primary_gaps(
        [float(row["time"]) for row in primary],
        [float(row["time"]) for row in primary if row["name"] in registered], declarations)
    return quality, gap, accepted


def prepare(raw_dir, stage, quarantines):
    import pycolmap as pc
    from builder.reference_geometry import save_json
    from builder.trajectory_quality import trajectory_diagnostics

    # A completed solver audit is required; never snapshot an active solve.
    registration = read_json(raw_dir / "registration_audit.json")
    records = read_rows(raw_dir / "frames.csv")
    order = list(dict.fromkeys(row["source"] for row in records))
    base_sources = [s["file"] for s in read_json(BASE / "frozen.json")["training_sources"]
                    if s["file"] != "map_pillar.mp4"]
    if order[:2] != list(NEW_SOURCES) or set(order[2:]) != set(base_sources) or len(order) != 13:
        raise ValueError("Expected both new training sources followed by the approved old 11 sources")
    if len({r["name"] for r in records}) != len(records):
        raise ValueError("Sampled image names must be unique")
    if any(int(r["source_id"]) != order.index(r["source"]) for r in records):
        raise ValueError("Source IDs must preserve route1=0, route2=1 and old11=2..12")
    for q in quarantines:
        samples = [r for r in records if r["source"] == q["source"]]
        if q["end_s"] > max(float(r["time"]) for r in samples):
            raise ValueError("Quarantine extends beyond the sampled recording")
        if not any(q["start_s"] <= float(r["time"]) <= q["end_s"] for r in samples):
            raise ValueError("Quarantine contains no sampled views")
    inputs = [raw_dir / name for name in ("frames.csv", "experiment.json", "registration_audit.json")]
    inputs += sorted((raw_dir / "sparse/0").glob("*.bin"))
    inputs.append(raw_dir / "sparse/0/vertical.json")
    signature = dict(raw=str(raw_dir.resolve()), quarantines=quarantines,
                     sha256={str(p.relative_to(raw_dir)): digest(p) for p in inputs})
    key = hashlib.sha256(json.dumps(signature, sort_keys=True).encode()).hexdigest()
    audit_file = stage / "curation_audit.json"
    if audit_file.exists():
        audit = read_json(audit_file)
        if audit["publication_input_sha256"] != key:
            raise ValueError("Stage belongs to different raw data/quarantines; use a new --stage directory")
        for name in ("frames.csv", "sources.csv", "new_sources.csv"):
            if digest(stage / name) != digest(raw_dir / name):
                raise ValueError("Publication must preserve every original sampled row")
        rec = pc.Reconstruction(stage / "sparse/0")
        check_poses(pc.Reconstruction(raw_dir / "sparse/0"), rec,
                    pc.Reconstruction(raw_dir / "anchor/sparse/0"), records, quarantines)
        require_quality(rec, records, quarantines)
        return audit
    if stage.exists() and any(stage.iterdir()):
        raise ValueError("Preparation requires an empty --stage directory; incomplete stages are retained")
    raw = pc.Reconstruction(raw_dir / "sparse/0")
    rec = pc.Reconstruction(raw_dir / "sparse/0")
    anchor = pc.Reconstruction(raw_dir / "anchor/sparse/0")
    if raw.num_reg_images() != registration["registered"]:
        raise ValueError("Raw model differs from its completed registration audit")
    exclusions = []
    for q in quarantines:
        names = [r["name"] for r in records if r["source"] == q["source"]
                 and q["start_s"] <= float(r["time"]) <= q["end_s"]]
        removed = []
        for name in names:
            image = rec.find_image_with_name(name)
            if image is not None and image.has_pose:
                rec.deregister_frame(image.frame_id)
                removed.append(name)
        exclusions.append(dict(q, sampled_views=len(names), excluded_registered_views=len(removed), names=names))
    pruned = 0
    for point_id in list(rec.points3D):
        if rec.point3D(point_id).track.length() < 2:
            rec.delete_point3D(point_id)
            pruned += 1
    if not rec.is_valid():
        raise ValueError("Curated reconstruction is invalid")
    old_change, retained_change = check_poses(raw, rec, anchor, records, quarantines)
    model = stage / "sparse/0"
    model.mkdir(parents=True)
    rec.write(model)
    shutil.copy2(raw_dir / "sparse/0/vertical.json", model / "vertical.json")
    for name in ("frames.csv", "sources.csv", "new_sources.csv"):
        shutil.copy2(raw_dir / name, stage / name)
    shutil.copytree(raw_dir / "images", stage / "images")
    with sqlite3.connect((raw_dir / "database.db").resolve().as_uri() + "?mode=ro", uri=True) as src:
        with sqlite3.connect(stage / "database.db") as dest:
            src.backup(dest)
    registered = {im.name for im in rec.images.values() if im.has_pose}
    missing = missing_intervals(records, registered)
    quality = trajectory_diagnostics(rec, tuples(records))
    save_json(stage / "trajectory_quality.json", quality)
    audit = dict(publication_input_sha256=key, inputs=signature, quarantines=exclusions,
                 partial_coverage=bool(quarantines or missing), unregistered_intervals=missing,
                 sampled_views=len(records), original_registered=raw.num_reg_images(), registered=rec.num_reg_images(),
                 remaining_old_views=3141, landmarks=rec.num_points3D(), explicit_short_track_prunes=pruned,
                 mean_reprojection_px=rec.compute_mean_reprojection_error(),
                 maximum_old_camera_matrix_change=old_change, maximum_retained_raw_camera_matrix_change=retained_change,
                 trajectory_quality=quality, new_training_sources=list(NEW_SOURCES), held_out_sources=[],
                 video7_is_training=True,
                 coverage_note="Partial means explicit quarantines or sampled-but-unregistered views remain. "
                               "All sample rows remain; missing intervals are not automatic primary-gap exemptions. "
                               "The retained walked network is not a free-space or occupancy map.")
    save_json(audit_file, audit)
    _, gap, accepted = require_quality(rec, records, quarantines)
    audit.update(maximum_primary_gap_s=gap, accepted_primary_gaps=accepted)
    save_json(audit_file, audit)
    print(json.dumps({k: audit[k] for k in ("registered", "landmarks", "partial_coverage",
                     "maximum_old_camera_matrix_change", "maximum_retained_raw_camera_matrix_change")}, indent=2), flush=True)
    return audit


def freeze(raw_dir, stage, quarantines, audit):
    import pycolmap as pc
    from builder import multi_geometry as geometry
    from builder.reference_geometry import save_json

    records = read_rows(stage / "frames.csv")
    rec = pc.Reconstruction(stage / "sparse/0")
    require_quality(rec, records, quarantines)
    if (stage / "frozen.json").exists():
        info = read_json(stage / "frozen.json")
        if info.get("publication_input_sha256") != audit["publication_input_sha256"]:
            raise ValueError("Incomplete or mismatched frozen manifest; inspect the stage before resuming")
        return
    base = read_json(BASE / "frozen.json")
    training = {entry["file"]: entry for entry in base["training_sources"]}
    order = list(dict.fromkeys(row["source"] for row in records))
    sources = [ROOT / "videos" / name for name in NEW_SOURCES]
    sources += [WORKSPACE / training[name]["relative_path"] for name in order[2:]]
    hashes = geometry._source_hashes(sources[:2]) + [training[name]["sha256"] for name in order[2:]]
    experiment = read_json(raw_dir / "experiment.json")
    expected = {entry["file"]: entry["sha256"] for entry in experiment["new_training_sources"]}
    if expected != dict(zip(NEW_SOURCES, hashes[:2])) or experiment.get("held_out_sources") != []:
        raise ValueError("Both new source hashes/training provenance must match the joint solve")
    with sqlite3.connect(stage / "database.db") as db:
        verified = db.execute("SELECT COUNT(*) FROM two_view_geometries WHERE rows>=15").fetchone()[0]
    info = geometry._finish(rec, sources, tuples(records), stage, 0, verified, hashes=hashes, trajectory_check=True,
                            declared_primary_gaps=[(q["start_s"], q["end_s"]) for q in quarantines
                                                   if q["source"] == NEW_SOURCES[0]])
    vertical = read_json(raw_dir / "sparse/0/vertical.json")
    save_json(stage / "sparse/0/vertical.json", vertical)
    anchor = dict(base=str(BASE), base_frozen_sha256=digest(BASE / "frozen.json"),
                  fixed_anchor=str(raw_dir / "anchor/sparse/0"), anchor_registered=3141,
                  maximum_old_camera_matrix_change=audit["maximum_old_camera_matrix_change"],
                  new_training_sources=experiment["new_training_sources"], held_out_sources=[],
                  excluded_source="map_pillar.mp4", video7_is_training=True)
    info.update(publication_input_sha256=audit["publication_input_sha256"], scene_vertical=vertical,
                partial_coverage=audit["partial_coverage"], coverage_warning=audit["coverage_note"],
                quarantined_intervals=[{k: v for k, v in q.items() if k != "names"} for q in audit["quarantines"]],
                unregistered_intervals=audit["unregistered_intervals"], curation_audit=audit,
                anchor_provenance=anchor, independent_validation_sources=[], held_out_sources=[],
                video7_is_training=True, replay_validation="Both new recordings are in-map self-checks, not independent accuracy validation",
                excluded_training_sources=[dict(file="map_pillar.mp4", used_views=0,
                    sampled=training["map_pillar.mp4"]["sampled"], reason="Previously audited pose discontinuity at 30.815-31.015 s")])
    save_json(stage / "frozen.json", info)
    print("[joint] Frozen both training sources; original vertical and sampled gaps retained", flush=True)


def assets(stage, output):
    from builder.assets import build_assets
    from builder.route_network import build_network
    from phone_pair_tools.map_store import read_map

    ready = (stage.parent / "runtime-ready").resolve()
    output = output.resolve()
    cache_root, map_root = (ROOT / ".cache").resolve(), (ROOT / "map").resolve()
    if (not ready.is_relative_to(cache_root) or ready == cache_root
            or not output.is_relative_to(map_root) or output == map_root):
        raise ValueError("Runtime staging/output must stay inside this project's .cache/ and map/ directories")
    if output.exists() or ready.exists():
        raise FileExistsError("Runtime destination/staging already exists; existing artifacts are never overwritten")
    build_assets(stage, ready)
    graph, plan = build_network(stage, ready)
    if graph["geometry_status"] != "passed" or graph["primary_source"] != NEW_SOURCES[0]:
        raise ValueError("Runtime geometry/destination guard failed; staged assets retained, destination not published")
    read_map(ready)
    output.parent.mkdir(parents=True, exist_ok=True)
    if not ready.resolve().is_relative_to(cache_root) or not output.resolve().is_relative_to(map_root):
        raise ValueError("Resolved publication paths changed outside the intended workspace")
    ready.rename(output)
    print(f"[joint] Runtime ready: {output}; A->B reachable={plan['reachable']}; default pointer unchanged", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--through", choices=("prepare", "freeze", "assets"), default="prepare")
    parser.add_argument("--quarantines", type=Path, help="Explicit reviewed JSON list; omitted means no quarantines")
    parser.add_argument("--raw", type=Path, default=RAW)
    parser.add_argument("--stage", type=Path, default=STAGE)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    args = parser.parse_args()
    quarantines = validate_quarantines(read_json(args.quarantines) if args.quarantines else [])
    raw, stage, output = (path.resolve() for path in (args.raw, args.stage, args.output))
    paths = (raw, stage, output)
    if any(a == b or a in b.parents or b in a.parents for i, a in enumerate(paths) for b in paths[i + 1:]):
        raise ValueError("Raw reconstruction, publication stage and runtime output must be separate directories")
    import cv2
    import pycolmap as pc
    cv2.setNumThreads(1)
    pc.logging.minloglevel = int(pc.logging.WARNING)
    audit = prepare(raw, stage, quarantines)
    if args.through == "prepare":
        return
    freeze(raw, stage, quarantines, audit)
    if args.through == "assets":
        assets(stage, output)


if __name__ == "__main__":
    main()
