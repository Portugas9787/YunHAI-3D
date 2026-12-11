"""Publish an independently reviewed 17-video candidate to a separate runtime.

Default --through check is read-only. Mutating stages require the SHA256 of the
exact audit reviewed by the operator. This assertion never overrides a failed
geometry, provenance, or gap gate. No quarantine, reconstruction, calibration
refinement, default-pointer update, or source exclusion is performed here.
"""
import argparse
from collections import defaultdict
from contextlib import closing
import hashlib
import json
import math
from pathlib import Path
import re
import shutil
import sqlite3
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
WORK = ROOT / ".cache/all_videos_20261203"
RAW = WORK / "reconstruction"
MODEL = WORK / "candidates/anchored/sparse/0"
STAGE = WORK / "publication/reconstruction"
OUTPUT = ROOT / "map/all_recordings_17_20261203"
INVENTORY = ROOT / "results/all_videos_20261203/input_inventory.json"
EXPECTED_SOURCES = {f"route_sample{i}.mp4" for i in range(1, 6)} | {
    f"video{i}.mp4" for i in range(1, 8)} | {
    "map_turn_around.mp4", "map_slow.mp4", "map_slow_around.mp4", "map_pillar.mp4", "map_tv.mp4"}
sys.path.insert(0, str(ROOT / "app"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from audit_all_videos_20261203 import read_manifest, validate_records, missing_intervals


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8-sig"))


def save_json(path, value):
    Path(path).write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")


def digest(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def model_hashes(model):
    model = Path(model)
    for name in ("cameras.bin", "images.bin", "points3D.bin"):
        if not (model / name).is_file() or not (model / name).stat().st_size:
            raise ValueError(f"Missing completed model file: {name}")
    return {path.name: digest(path) for path in sorted(model.glob("*.bin"))}


def reviewed_audit_gate(model, manifest, audit_path, reviewed_sha256, *, require_review):
    audit = read_json(audit_path)
    if require_review and (not reviewed_sha256 or reviewed_sha256.lower() != digest(audit_path)):
        raise ValueError("Mutating stages require --reviewed-audit-sha256 for this exact reviewed audit")
    if reviewed_sha256 is not None and reviewed_sha256.lower() != digest(audit_path):
        raise ValueError("The reviewed audit SHA256 does not match this file")
    if audit.get("synthetic_self_test"):
        raise ValueError("A synthetic self-test audit cannot authorize a candidate")
    inputs = audit.get("inputs", {})
    if inputs.get("model_file_sha256") != model_hashes(model):
        raise ValueError("Candidate model bytes differ from the independently audited model")
    if inputs.get("manifest_sha256") != digest(manifest):
        raise ValueError("Sample manifest differs from the independently audited manifest")
    if audit.get("continuity_screen_passed") is not True:
        raise ValueError("Independent audit failed the continuity screen; publication is refused")
    if audit.get("manifest_covers_all_registered") is not True:
        raise ValueError("Independent audit reports registered views outside the sample manifest")
    return audit


def inventory_gate(inventory_path, records):
    grouped = validate_records(records)
    if set(grouped) != EXPECTED_SOURCES:
        raise ValueError("The complete manifest must contain all seventeen expected training sources")
    order = [source for source, _ in sorted(grouped.items(), key=lambda item: item[1][0][4])]
    if [grouped[s][0][4] for s in order] != list(range(17)) or order[0] != "route_sample1.mp4":
        raise ValueError("Source IDs must be 0..16 with route_sample1.mp4 as primary source 0")
    if list(dict.fromkeys(r[3] for r in records)) != order:
        raise ValueError("Manifest source order must agree with its source IDs")
    inventory = read_json(inventory_path)
    selected = inventory.get("selected", [])
    if inventory.get("selected_count") != 17 or len(selected) != 17 or {s["name"] for s in selected} != EXPECTED_SOURCES:
        raise ValueError("Input inventory must select exactly the seventeen training videos")
    by_name = {s["name"]: s for s in selected}
    sources, hashes = [], []
    for name in order:
        entry = by_name[name]
        source = Path(entry["path"]).resolve()
        expected = entry.get("sha256", "")
        if source.name != name or not re.fullmatch(r"[0-9a-fA-F]{64}", expected):
            raise ValueError(f"Full video SHA256 and matching filename required: {name}")
        actual = digest(source)
        if actual != expected.lower():
            raise ValueError(f"Original video SHA256 differs from input inventory: {name}")
        sources.append(source)
        hashes.append(actual)
    if len(set(hashes)) != 17:
        raise ValueError("Different selected sources must not be byte-identical video copies")
    return sources, hashes


def camera_gate(rec, baseline):
    if set(rec.cameras) != {1} or set(baseline.cameras) != {1}:
        raise ValueError("Only the supported single baseline camera with camera_id=1 may be published")
    camera, reference = rec.cameras[1], baseline.cameras[1]
    params, expected = np.asarray(camera.params), np.asarray(reference.params)
    if (camera.model_name != reference.model_name or camera.model_name != "SIMPLE_PINHOLE"
            or camera.width != reference.width or camera.height != reference.height
            or params.shape != (3,) or expected.shape != (3,) or not np.isfinite(params).all()
            or params[0] <= 0 or not np.allclose(params, expected, rtol=1e-7, atol=1e-9)):
        raise ValueError("Candidate camera is incompatible with the baseline pinhole calibration")
    if any(im.has_pose and im.camera_id != 1 for im in rec.images.values()):
        raise ValueError("Registered views reference an unsupported camera")


def provenance_gate(reconstruction, solve_path, records, video_hashes):
    from build_all_videos_20261203 import signature

    inputs = read_json(reconstruction / "inputs.json")
    identity = {k: v for k, v in inputs.items() if k != "manifest_hash"}
    marker = signature(identity)
    if inputs.get("manifest_hash") != marker or read_json(solve_path).get("manifest_hash") != marker:
        raise ValueError("Completed solve does not match the guarded modeling inputs")
    if inputs.get("sources") != video_hashes:
        raise ValueError("Current video inventory differs from the video hashes recorded at modeling time")
    original = [(r["name"], int(r["frame"]), float(r["time"]), r["source"], int(r["source_id"]))
                for r in inputs["records"]]
    if original != records:
        raise ValueError("Sample manifest differs from the complete guarded modeling records")
    return dict(modeling_inputs_sha256=digest(reconstruction / "inputs.json"),
                completed_solve_sha256=digest(solve_path), modeling_manifest_hash=marker)


def cache_input_hashes(reconstruction, records):
    from build_all_videos_20261203 import feature_fingerprint

    return dict(feature_database_sha256=feature_fingerprint(reconstruction / "database.db", [r[0] for r in records]),
                sampled_image_sha256={r[0]: digest(reconstruction / "images" / r[0]) for r in records})


def coverage_report(records, registered):
    """Report missing rows and unsupported time intervals; never erase them."""
    result = []
    for source, rows in validate_records(records).items():
        sampled_times = [r[2] for r in rows]
        cadence = float(np.median(np.diff(sampled_times))) if len(rows) > 1 else None
        allowed = max(.85, 1.5 * cadence) if cadence is not None else .85
        found = [r for r in rows if r[0] in registered]
        gaps = [dict(a=a[0], b=b[0], time_a=a[2], time_b=b[2], duration_s=b[2]-a[2])
                for a, b in zip(found, found[1:]) if b[2]-a[2] > allowed]
        result.append(dict(source=source, source_id=rows[0][4], sampled=len(rows), registered=len(found),
            registration_rate=len(found)/len(rows), sampled_interval_median_s=cadence,
            graph_time_gap_limit_s=allowed, missing_intervals=missing_intervals(rows, registered),
            unsupported_time_gaps=gaps, first_registered_s=found[0][2] if found else None,
            last_registered_s=found[-1][2] if found else None))
    return result


def geometry_gate(rec, records, sources):
    from builder import multi_geometry as geometry
    from builder.trajectory_quality import trajectory_diagnostics, require_continuous_trajectory

    registered = {im.name for im in rec.images.values() if im.has_pose}
    if not registered <= {r[0] for r in records}:
        raise ValueError("Candidate contains registered views absent from the complete sample manifest")
    weak = [(im.name, int(im.num_points3D)) for im in rec.images.values()
            if im.has_pose and im.num_points3D < 3]
    if weak:
        examples = ", ".join(f"{name}:{count}" for name, count in weak[:8])
        raise ValueError(f"{len(weak)} registered views have fewer than 3 supporting 3D points; "
                         f"example name:point_count values: {examples}. "
                         "Underconstrained registered poses cannot be published.")
    if not rec.is_valid() or rec.num_points3D() < 18:
        raise ValueError("Candidate reconstruction is invalid or has insufficient valid 3D landmarks")
    # Invalid COLMAP projections can yield finite float-limit sentinels (~1e154)
    # even when Ceres marks its solution usable. This is a numerical-failure
    # ceiling only, not an ordinary reprojection-accuracy acceptance threshold.
    mean_error = float(rec.compute_mean_reprojection_error())
    invalid = [(int(pid), float(point.error)) for pid, point in rec.points3D.items()
               if not math.isfinite(float(point.error)) or abs(float(point.error)) >= 1e100]
    if invalid or not math.isfinite(mean_error) or abs(mean_error) >= 1e100:
        examples = ", ".join(f"{pid}:{error:.6g}px" for pid, error in invalid[:5]) or "none"
        raise ValueError(f"{len(invalid)} points have invalid projection errors "
                         f"(non-finite or >=1e100 px); mean={mean_error:.6g}px; "
                         f"example point IDs/errors: {examples}. Numerical projection failure; publication refused.")
    quality = trajectory_diagnostics(rec, records)
    require_continuous_trajectory(quality)
    counts, connections = geometry._check_connections(rec, records, sources)
    primary = sorted((r for r in records if r[4] == 0), key=lambda r: r[2])
    times = [r[2] for r in primary if r[0] in registered]
    gap, _ = geometry._check_primary_gaps([r[2] for r in primary], times)
    # Match the stricter existing runtime destination guard before building assets.
    if primary[-1][2] - times[-1] > .85:
        raise ValueError("Primary destination is not recovered within the runtime's 0.85 s endpoint limit")
    coverage = coverage_report(records, registered)
    return dict(trajectory_quality=quality, source_connections=connections,
                registered_by_source={s.name: counts[i] for i, s in enumerate(sources)},
                primary_maximum_gap_s=gap, source_coverage=coverage,
                partial_coverage=any(s["missing_intervals"] or s["unsupported_time_gaps"] for s in coverage),
                sampled=len(records), registered=len(registered), landmarks=rec.num_points3D())


def database_gate(reconstruction, rec, records):
    manifest_names = {r[0] for r in records}
    with closing(sqlite3.connect((reconstruction / "database.db").as_uri() + "?mode=ro", uri=True)) as db:
        rows = db.execute("SELECT image_id,name,camera_id FROM images").fetchall()
        cameras = db.execute("SELECT camera_id FROM cameras").fetchall()
        for im in rec.images.values():
            if not im.has_pose:
                continue
            item = db.execute("SELECT rows,cols,data FROM keypoints WHERE image_id=?", (im.image_id,)).fetchone()
            model_xy = np.array([p.xy for p in im.points2D])
            if item is None or item[0] != len(model_xy) or item[1] < 2:
                raise ValueError(f"Database keypoints differ from the modeled observations: {im.name}")
            raw_xy = np.frombuffer(item[2], dtype=np.float32).reshape(item[0], item[1])[:, :2]
            if not np.allclose(raw_xy, model_xy, rtol=0, atol=1e-5):
                raise ValueError(f"Database keypoint coordinates differ from the model: {im.name}")
    by_name = {name: (ident, camera) for ident, name, camera in rows}
    if set(by_name) != manifest_names or cameras != [(1,)]:
        raise ValueError("Database samples/camera differ from the complete unified manifest")
    if any(by_name[im.name] != (im.image_id, im.camera_id) for im in rec.images.values() if im.has_pose):
        raise ValueError("Candidate image IDs or camera IDs differ from the source database")
    image_root = (reconstruction / "images").resolve()
    for name in manifest_names:
        path = (image_root / name).resolve()
        if not path.is_relative_to(image_root) or not path.is_file():
            raise ValueError(f"Sample image missing or outside the image directory: {name}")


def validate_network(graph, records, registered, *, reconstruction=None, coordinates=None):
    """Reject gaps/recording boundaries or geometry invented by export."""
    order = list(dict.fromkeys(r[3] for r in records))
    ordered = sorted(records, key=lambda r: (order.index(r[3]), r[2]))
    gap_limits = {s["source"]: s["graph_time_gap_limit_s"] for s in coverage_report(records, registered)}
    nodes = {n["id"]: n for n in graph["nodes"]}
    original = {n["name"]: n for n in nodes.values() if n.get("sample_index") is not None}
    if set(original) != registered:
        raise ValueError("Graph must retain every registered sample, including disconnected nodes")
    for name, node in original.items():
        i = node["sample_index"]
        if not isinstance(i, int) or not 0 <= i < len(ordered) or ordered[i][0] != name:
            raise ValueError("Graph sample indices differ from the complete manifest")
    if reconstruction is not None or coordinates is not None:
        if reconstruction is None or coordinates is None:
            raise ValueError("Model and coordinates must be supplied together for projection validation")
        basis, origin = np.asarray(coordinates["basis"], float), np.asarray(coordinates["origin"], float)
        if (basis.shape != (2, 3) or origin.shape != (3,) or not np.isfinite(basis).all()
                or not np.isfinite(origin).all() or not np.allclose(basis @ basis.T, np.eye(2), atol=1e-6)):
            raise ValueError("Invalid model projection basis/origin")
        for im in reconstruction.images.values():
            if im.has_pose:
                expected = basis @ (im.projection_center() - origin)
                if not np.allclose(original[im.name]["xy"], expected, rtol=1e-9, atol=1e-9):
                    raise ValueError(f"Graph node differs from the actual model projection: {im.name}")
    groups = defaultdict(list)
    for edge in graph["edges"]:
        a, b = nodes[edge["source"]], nodes[edge["target"]]
        if edge["kind"] == "junction":
            if edge["cost"] != 0 or not np.allclose(a["xy"], b["xy"], rtol=0, atol=1e-9):
                raise ValueError("Junction must be an existing exact crossing, not a spatial bridge")
        elif edge["kind"] == "observed":
            expected_path = np.asarray([a["xy"], b["xy"]], dtype=float)
            path = np.asarray(edge["path_relative_xy"], dtype=float)
            if (path.shape != (2, 2) or not np.isfinite(path).all()
                    or not np.allclose(path, expected_path, rtol=0, atol=1e-9)
                    or not math.isclose(float(edge["cost"]), float(np.linalg.norm(path[1]-path[0])),
                                        rel_tol=1e-8, abs_tol=1e-9)):
                raise ValueError("Observed edge geometry/cost differs from its recorded endpoints")
            groups[edge["observed_edge_id"]].append(edge)
        else:
            raise ValueError("Unsupported route edge kind")
    for edges in groups.values():
        ids = {e[k] for e in edges for k in ("source", "target")}
        ends = sorted((nodes[n] for n in ids if nodes[n].get("sample_index") is not None),
                      key=lambda n: n["sample_index"])
        if len(ends) != 2:
            raise ValueError("Observed edge must have exactly two original sampled endpoints")
        a, b = ends
        ia, ib = a["sample_index"], b["sample_index"]
        if ib != ia + 1 or ordered[ia][3] != ordered[ib][3]:
            raise ValueError("Observed route edges require consecutive valid samples from the same recording")
        if ordered[ib][2] - ordered[ia][2] > gap_limits[ordered[ia][3]]:
            raise ValueError("Observed route edge bridges an unsupported time gap")
        expected = float(np.linalg.norm(np.asarray(a["xy"])-b["xy"]))
        total = sum(float(e["cost"]) for e in edges)
        if not math.isfinite(total) or not math.isclose(total, expected, rel_tol=1e-8, abs_tol=1e-9):
            raise ValueError("Split observed edge changed its recorded path length")
    return dict(observed_segments=len(groups), junctions=sum(e["kind"] == "junction" for e in graph["edges"]))


def verify_stage(stage, publication):
    if (model_hashes(stage / "sparse/0") != publication["model_file_sha256"]
            or digest(stage / "frames.csv") != publication["manifest_sha256"]):
        raise ValueError("Publication stage changed candidate geometry or removed/reordered sampled rows")
    if cache_input_hashes(stage, read_manifest(stage / "frames.csv")) != publication["cache_input_hashes"]:
        raise ValueError("Publication stage feature database or sampled images differ from the checked inputs")


def prepare(model, reconstruction, stage, publication):
    audit_file = stage / "publication_audit.json"
    if audit_file.exists():
        previous = read_json(audit_file)
        if previous.get("publication_input_sha256") != publication["publication_input_sha256"]:
            raise ValueError("Existing stage belongs to different reviewed inputs; use a new stage")
        verify_stage(stage, publication)
        return
    if stage.exists() and any(stage.iterdir()):
        raise ValueError("Preparation requires an empty stage; incomplete artifacts are retained")
    target = stage / "sparse/0"
    target.mkdir(parents=True)
    for name in publication["model_file_sha256"]:
        shutil.copy2(model / name, target / name)
    shutil.copy2(reconstruction / "frames.csv", stage / "frames.csv")
    # Build steps only read input images; hard links avoid a second large cache.
    def link_or_copy(source, destination):
        try:
            Path(destination).hardlink_to(source)
        except OSError:
            shutil.copy2(source, destination)
        return str(destination)
    shutil.copytree(reconstruction / "images", stage / "images", copy_function=link_or_copy)
    with closing(sqlite3.connect((reconstruction / "database.db").as_uri() + "?mode=ro", uri=True)) as src:
        with closing(sqlite3.connect(stage / "database.db")) as dest:
            src.backup(dest)
    verify_stage(stage, publication)
    save_json(stage / "reviewed_candidate_audit.json", publication["independent_audit"])
    save_json(audit_file, publication)


def freeze(stage, sources, hashes, publication):
    import pycolmap as pc
    from builder import multi_geometry as geometry

    verify_stage(stage, publication)
    if (stage / "frozen.json").exists():
        if read_json(stage / "frozen.json").get("publication_input_sha256") != publication["publication_input_sha256"]:
            raise ValueError("Existing frozen metadata lacks this publication identity; inspect the stage")
        return
    with closing(sqlite3.connect(stage / "database.db")) as db:
        pairs = db.execute("SELECT COUNT(*) FROM two_view_geometries WHERE rows>=15").fetchone()[0]
    records = read_manifest(stage / "frames.csv")
    info = geometry._finish(pc.Reconstruction(stage / "sparse/0"), sources, records, stage, 0, pairs,
                            hashes=hashes, trajectory_check=True)
    info.update(publication_input_sha256=publication["publication_input_sha256"],
                reviewed_candidate_audit_sha256=publication["audit_sha256"],
                source_inventory_sha256=publication["inventory_sha256"],
                partial_coverage=publication["partial_coverage"], source_coverage=publication["source_coverage"],
                quarantined_intervals=[], excluded_training_sources=[], held_out_sources=[],
                independent_validation_sources=[], video7_is_training=True,
                coverage_warning="All 17 recordings are mapping data. Missing samples and time gaps remain disconnected. "
                    "Recorded camera centerlines do not certify free space, obstacle clearance, or full venue coverage.",
                calibration_policy="Shared baseline camera1; equal image dimensions do not establish equal FOV across videos.",
                replay_validation="In-map self-check only; no independent accuracy validation",
                publication_audit=publication)
    save_json(stage / "frozen.json", info)
    verify_stage(stage, publication)


def assets(stage, output, publication):
    import pycolmap as pc
    from builder.assets import build_assets
    from builder.route_network import build_network
    from phone_pair_tools.map_store import read_map

    ready = stage.parent / "runtime-ready"
    if ready.exists() or output.exists():
        raise FileExistsError("Runtime staging/output already exists; existing maps are never overwritten")
    verify_stage(stage, publication)
    build_assets(stage, ready)
    graph, plan = build_network(stage, ready)
    rec = pc.Reconstruction(stage / "sparse/0")
    registered = {im.name for im in rec.images.values() if im.has_pose}
    coordinates = read_json(ready / "coordinates.json")
    if graph["map_coordinates_sha256"] != digest(ready / "coordinates.json"):
        raise ValueError("Route graph is bound to different runtime coordinates")
    network_check = validate_network(graph, read_manifest(stage / "frames.csv"), registered,
                                     reconstruction=rec, coordinates=coordinates)
    if graph["geometry_status"] != "passed" or graph["primary_source"] != "route_sample1.mp4":
        raise ValueError("Runtime geometry/destination gate failed; assets retained in the separate stage")
    # Disconnected pieces remain visible. A->B failure is reported rather than
    # repaired by snapping, adding edges, or deleting the disconnected views.
    result = dict(network_check, component_count=graph["component_count"],
        initial_plan_reachable=plan["reachable"], initial_plan_reason=plan["reason"],
        initial_plan_cost=plan["cost"], partial_coverage=publication["partial_coverage"],
        all_sources_are_training=True, independent_validation=False, default_pointer_changed=False,
        caveat="A* reachability describes only the reconstructed walked graph; it does not establish free space.")
    save_json(ready / "publication_result.json", result)
    save_json(stage / "publication_result.json", result)
    read_map(ready)
    verify_stage(stage, publication)
    output.parent.mkdir(parents=True, exist_ok=True)
    ready.rename(output)
    print(json.dumps(dict(runtime=str(output), **result), ensure_ascii=False, indent=2), flush=True)


def paths_gate(model, reconstruction, stage, output):
    cache, maps = (ROOT / ".cache").resolve(), (ROOT / "map").resolve()
    if not stage.is_relative_to(cache) or stage == cache or not output.is_relative_to(maps) or output == maps:
        raise ValueError("Publication stage/output must be separate children of this project's .cache/ and map/")
    for source in (model, reconstruction):
        if stage == source or stage in source.parents or source in stage.parents:
            raise ValueError("Publication stage must be separate from the raw candidate/reconstruction")
    if stage == output or stage in output.parents or output in stage.parents:
        raise ValueError("Stage and runtime output must be separate")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--through", choices=("check", "prepare", "freeze", "assets"), default="check")
    parser.add_argument("--model", type=Path, default=MODEL)
    parser.add_argument("--reconstruction", type=Path, default=RAW)
    parser.add_argument("--inventory", type=Path, default=INVENTORY)
    parser.add_argument("--audit", required=True, type=Path, help="Independent audit_all_videos_20261203.py audit.json")
    parser.add_argument("--reviewed-audit-sha256", help="SHA256 of the exact independently reviewed audit; required to mutate")
    parser.add_argument("--baseline", type=Path, help="Baseline camera model, default reconstruction/anchor/sparse/0")
    parser.add_argument("--solve-report", type=Path, help="Completed solve.json; defaults to model's sparse/0 grandparent")
    parser.add_argument("--stage", type=Path, default=STAGE)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    args = parser.parse_args(argv)
    model, reconstruction, stage, output = (p.resolve() for p in (args.model, args.reconstruction, args.stage, args.output))
    baseline = (args.baseline or reconstruction / "anchor/sparse/0").resolve()
    solve_path = (args.solve_report or model.parent.parent / "solve.json").resolve()
    paths_gate(model, reconstruction, stage, output)
    manifest = reconstruction / "frames.csv"
    audit_sha, inventory_sha = digest(args.audit), digest(args.inventory)
    baseline_hashes = model_hashes(baseline)
    independent = reviewed_audit_gate(model, manifest, args.audit, args.reviewed_audit_sha256,
                                    require_review=args.through != "check")
    records = read_manifest(manifest)
    sources, hashes = inventory_gate(args.inventory, records)
    video_hashes = dict(zip([s.name for s in sources], hashes))
    provenance = provenance_gate(reconstruction, solve_path, records, video_hashes)
    import cv2
    import pycolmap as pc
    cv2.setNumThreads(1)
    pc.logging.minloglevel = int(pc.logging.WARNING)
    rec = pc.Reconstruction(model)
    camera_gate(rec, pc.Reconstruction(baseline))
    database_gate(reconstruction, rec, records)
    checked = geometry_gate(rec, records, sources)
    cache_hashes = cache_input_hashes(reconstruction, records)
    identity = dict(model_file_sha256=model_hashes(model), manifest_sha256=digest(manifest),
                    inventory_sha256=digest(args.inventory), audit_sha256=digest(args.audit),
                    baseline_model_file_sha256=model_hashes(baseline), video_sha256=video_hashes,
                    cache_input_hashes=cache_hashes, **provenance)
    if (identity["model_file_sha256"] != independent["inputs"]["model_file_sha256"]
            or identity["manifest_sha256"] != independent["inputs"]["manifest_sha256"]
            or identity["audit_sha256"] != audit_sha or identity["inventory_sha256"] != inventory_sha
            or identity["baseline_model_file_sha256"] != baseline_hashes
            or provenance != provenance_gate(reconstruction, solve_path, records, video_hashes)):
        raise ValueError("Inputs changed during validation; wait for all writers to close and repeat the independent audit")
    key = hashlib.sha256(json.dumps(identity, sort_keys=True).encode()).hexdigest()
    publication = dict(**identity, **checked, publication_input_sha256=key,
        candidate_model=str(model), reconstruction=str(reconstruction), independent_audit=independent,
        reviewed_audit_sha256=args.reviewed_audit_sha256, all_sources_are_training=True,
        excluded_sources=[], quarantines=[], held_out_sources=[], default_pointer_changed=False)
    print(json.dumps(dict(through=args.through, passed=True, registered=checked["registered"], sampled=len(records),
        partial_coverage=checked["partial_coverage"], publication_input_sha256=key,
        note="Deterministic gates passed; metric accuracy and obstacle clearance are not established."), indent=2), flush=True)
    if args.through == "check":
        return
    prepare(model, reconstruction, stage, publication)
    if args.through == "prepare":
        return
    freeze(stage, sources, hashes, publication)
    if args.through == "assets":
        assets(stage, output, publication)


if __name__ == "__main__":
    main()
