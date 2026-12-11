"""Review and separately publish the 16-source, video7-excluded experiment.

Default `check` is read-only. No reconstruction, quarantine, feature reindexing,
runtime launch, or current.json switch is performed. The raw matching database
retains its verification-prior camera; the candidate owns its reference cameras.
An independently reviewed audit and every original geometry guard are required.
"""
import argparse
from collections import Counter
from contextlib import closing
import gc
import hashlib
import json
from pathlib import Path, PureWindowsPath
import re
import shutil
import sqlite3
import sys
from types import SimpleNamespace

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "app"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import publish_all_videos_20261203 as previous
from publish_all_videos_20261203 import (read_json, save_json, digest, model_hashes, read_manifest,
    validate_records, reviewed_audit_gate, geometry_gate, validate_network, cache_input_hashes)
from build_all_videos_20261203 import signature

WORK = ROOT / ".cache/holdout_video7_20261204"
RAW = WORK / "reconstruction"
STAGE = WORK / "publication/reconstruction"
OUTPUT = ROOT / "map/all_recordings_16_holdout_video7_20261204"
INVENTORY = ROOT / "results/all_videos_20261203/input_inventory.json"
TRAINING_SOURCES = previous.EXPECTED_SOURCES - {"video7.mp4"}
ORIGIN_FILES = ("inputs.json", "sources.csv", "preparation.complete", "matching.complete",
                "image_hashes.json", "candidate_pairs.txt", "pairs.complete", "matching.request.json")
COMPLETED_PHASES = {"positioning_complete", "fixed_rotation_complete", "joint_complete",
                    "retriangulation_complete", "reregistration_complete",
                    "group_focal_only_complete", "group_joint_complete"}
COMPLETION_NAMES = {"positioning.json","refinement.json","retriangulation.json",
                    "reregistration.json","group_intrinsics.json"}
DEFAULT_ROUTE_SOURCES = [f"route_sample{i}.mp4" for i in range(1,6)]
ROUTE_METADATA_KEYS = ("localization_sources", "route_sources", "localization_only_sources",
                       "route_sources_explicit", "source_role_counts", "source_role_coverage", "unknown_samples")


def json_bytes(value):
    return (json.dumps(value, ensure_ascii=False, sort_keys=True, indent=2, allow_nan=False) + "\n").encode("utf-8")


def route_metadata(records, registered, requested=None):
    from builder.route_network import source_roles, source_role_evidence
    sources = list(dict.fromkeys(r[3] for r in records))
    primary = next((r[3] for r in records if r[4] == 0), None)
    roles = source_roles({"route_sources": DEFAULT_ROUTE_SOURCES if requested is None else requested}, sources, primary)
    ordered = sorted(records, key=lambda r: (sources.index(r[3]), r[2]))
    frames = [dict(zip(("name","frame","time","source","source_id"),r)) for r in ordered]
    evidence = source_role_evidence(frames, registered, roles)
    evidence["source_role_coverage"] = evidence.pop("source_coverage")
    return dict(**roles, **evidence)


def validate_route_network(graph, records, registered, *, reconstruction, coordinates, route_sources):
    """Validate roads against the full manifest/model without relabeling training."""
    metadata = route_metadata(records, registered, route_sources)
    expected = {k:v for k,v in metadata.items() if k != "source_role_coverage"}
    expected["source_coverage"] = metadata["source_role_coverage"]
    if any(graph.get(k) != v for k,v in expected.items()):
        raise ValueError("Runtime route-role or complete unknown/source accounting differs from the training manifest")
    if (graph.get("source_videos") != metadata["route_sources"]
            or any(n.get("source_id") not in route_sources for n in graph["nodes"])):
        raise ValueError("Runtime contains road observations from localization-only sources")
    actual_registered = {im.name for im in reconstruction.images.values() if im.has_pose}
    if actual_registered != registered:
        raise ValueError("Full registered training inventory differs from the model")
    selected = {r[0] for r in records if r[3] in route_sources} & registered
    # The unchanged generic validator retains full-manifest indices and gap
    # rules; only its required road-node inventory/projected views are scoped.
    selected_views = SimpleNamespace(images={i:im for i,im in reconstruction.images.items() if im.name in selected})
    check = validate_network(graph, records, selected, reconstruction=selected_views, coordinates=coordinates)
    observed = {e["observed_edge_id"] for e in graph["edges"] if e["kind"] == "observed"}
    candidates = {c["id"]:c for c in graph["junction_candidates"]}
    for edge in graph["edges"]:
        if edge["kind"] == "junction":
            c = candidates.get(edge.get("candidate_id"), {})
            if (not c.get("accepted") or c.get("source_edge_id") not in observed or c.get("target_edge_id") not in observed
                    or set(c.get("junction_node_ids",[])) != {edge["source"],edge["target"]}):
                raise ValueError("Road junction lacks both retained observed-segment evidence")
    return check


def source_gate(inventory_path, inputs, records):
    grouped = validate_records(records)
    if set(grouped) != TRAINING_SOURCES or set(inputs.get("sources", {})) != TRAINING_SOURCES:
        raise ValueError("Exactly the sixteen training sources must remain; video7 is held out")
    order = [s for s in sorted(grouped, key=lambda s:grouped[s][0][4])]
    if ([grouped[s][0][4] for s in order] != list(range(16)) or order[0] != "route_sample1.mp4"
            or list(dict.fromkeys(r[3] for r in records)) != order):
        raise ValueError("Training source IDs/order must be 0..15 with route_sample1 primary")
    expected_records = [dict(zip(("name","frame","time","source","source_id"),r)) for r in records]
    if inputs.get("records") != expected_records or inputs.get("held_out_sources") != ["video7.mp4"]:
        raise ValueError("Modeled records or declared held-out partition disagree")
    inventory = read_json(inventory_path)
    selected = inventory.get("selected", [])
    if (inventory.get("selected_count") != 17 or len(selected) != 17
            or {s["name"] for s in selected} != previous.EXPECTED_SOURCES):
        raise ValueError("Require the original seventeen-source inventory for named hash comparison")
    by_name = {s["name"]:s for s in selected}
    held_hash = inputs.get("held_out_sha256", {}).get("video7.mp4")
    if (not isinstance(held_hash,str) or not re.fullmatch(r"[0-9a-f]{64}",held_hash)
            or held_hash != by_name["video7.mp4"].get("sha256")):
        raise ValueError("Held-out video SHA256 differs from the original inventory")
    hashes, sources = [], []
    for name in order:
        item = by_name[name]
        sha = inputs["sources"][name]
        path = Path(item["path"]).resolve()
        if (not isinstance(sha,str) or not re.fullmatch(r"[0-9a-f]{64}",sha)
                or item.get("sha256") != sha or path.name != name or digest(path) != sha):
            raise ValueError(f"Training source SHA256 differs from modeling inputs/inventory: {name}")
        sources.append(path); hashes.append(sha)
    if len(set(hashes)) != 16 or held_hash in hashes:
        raise ValueError("Duplicate video hashes would leak the held-out query into training")
    return sources, hashes


def query_prior(inputs):
    from prepare_holdout_20261204 import camera_prior
    declared = inputs["calibration"]
    actual = camera_prior(declared["file"], inputs["sources"], inputs["held_out_sha256"]["video7.mp4"])
    if actual != declared:
        raise ValueError("Pre-holdout calibration artifact/provenance changed since preparation")
    return dict(model="SIMPLE_PINHOLE", width=960, height=540, params=actual["params"],
        provenance=dict(kind="fixed_pre_video7_query_prior", calibration_file=actual["file"],
            calibration_sha256=actual["sha256"], provenance_file=actual["provenance_file"],
            provenance_sha256=actual["provenance_sha256"], declared_sources=actual["declared_sources"],
            held_out_sources=["video7.mp4"], derived_from_candidate_reference_intrinsics=False,
            fitted_to_query_video=False, physical_calibration_verified=False))


def reference_camera_gate(rec, records):
    grouped = validate_records(records)
    if len(rec.cameras) not in (1, len(grouped)):
        raise ValueError("Reference cameras must be shared or one separate group per training source")
    cameras = []
    for ident, camera in sorted(rec.cameras.items()):
        params = np.asarray(camera.params)
        if (camera.model_name != "SIMPLE_PINHOLE" or (camera.width,camera.height) != (960,540)
                or params.shape != (3,) or not np.isfinite(params).all() or params[0] <= 0
                or not 0 <= params[1] <= 960 or not 0 <= params[2] <= 540):
            raise ValueError("Reference camera must have valid SIMPLE_PINHOLE parameters on the 960x540 canvas")
        cameras.append(dict(camera_id=int(ident),model=camera.model_name,width=960,height=540,params=params.tolist()))
    rows = {r[0]:r for r in records}
    groups = {}
    for image in rec.images.values():
        if image.name not in rows or image.camera_id not in rec.cameras:
            raise ValueError("Model image/camera is outside the training manifest")
        source = rows[image.name][3]
        if groups.setdefault(source,int(image.camera_id)) != image.camera_id:
            raise ValueError(f"A source uses multiple reference camera groups: {source}")
    if set(groups) != set(grouped):
        raise ValueError("Every training source needs a recoverable reference camera group")
    if len(rec.cameras)>1 and set(groups.values()) != set(rec.cameras):
        raise ValueError("Per-source camera groups must be distinct and account for every camera")
    return dict(shared_intrinsics=len(rec.cameras)==1, reference_cameras=cameras,
                reference_camera_by_source=groups)


def database_gate(reconstruction, rec, records, calibration):
    """Keep raw camera1 verification metadata; compare measured feature indices exactly."""
    reconstruction = Path(reconstruction)
    names = {r[0] for r in records}
    with closing(sqlite3.connect((reconstruction/"database.db").resolve().as_uri()+"?mode=ro",uri=True)) as db:
        cameras = db.execute("SELECT camera_id,model,width,height,params FROM cameras").fetchall()
        if (len(cameras)!=1 or cameras[0][:4]!=(1,0,960,540)
                or not np.array_equal(np.frombuffer(cameras[0][4],np.float64),calibration["params"])):
            raise ValueError("Raw database camera1 must retain the declared verification prior")
        raw = {name:(ident,cid) for ident,name,cid in db.execute("SELECT image_id,name,camera_id FROM images")}
        if set(raw)!=names or any(cid!=1 for ident,cid in raw.values()):
            raise ValueError("Raw database image inventory must equal the complete training manifest")
        for name,(ident,cid) in raw.items():
            k = db.execute("SELECT rows,cols,data FROM keypoints WHERE image_id=?",(ident,)).fetchone()
            d = db.execute("SELECT rows,cols,data FROM descriptors WHERE image_id=?",(ident,)).fetchone()
            if (k is None or d is None or k[0]!=d[0] or k[1]<2 or d[1]!=128
                    or len(k[2] or b"")!=k[0]*k[1]*4 or len(d[2] or b"")!=d[0]*128):
                raise ValueError(f"Incomplete original feature indices/descriptor bytes: {name}")
        for image in rec.images.values():
            if image.name not in raw or raw[image.name][0]!=image.image_id:
                raise ValueError(f"Model image ID differs from original feature indices: {image.name}")
            if not image.has_pose:
                continue
            count,cols,blob = db.execute("SELECT rows,cols,data FROM keypoints WHERE image_id=?",(image.image_id,)).fetchone()
            actual = np.asarray([p.xy for p in image.points2D],dtype=float).reshape(-1,2)
            raw_xy = np.frombuffer(blob,np.float32).reshape(count,cols)[:,:2]
            if actual.shape!=raw_xy.shape or not np.allclose(actual,raw_xy,rtol=0,atol=1e-5):
                raise ValueError(f"Model keypoint XY/index order differs from raw features: {image.name}")
    for name in names:
        image = reconstruction/"images"/name
        if Path(name).name!=name or not image.is_file():
            raise ValueError(f"Training JPEG missing or outside the sample directory: {name}")
    return dict(raw_camera_id=1, raw_camera_params=list(calibration["params"]),
                reference_camera_ids_may_differ=True, feature_index_remapping=False,
                role="Raw training-only two-view verification database; reference camera calibration is stored in the candidate model")


def completion_gate(path, model, reconstruction, manifest_hash):
    report = read_json(path)
    if (report.get("phase") not in COMPLETED_PHASES or report.get("numerically_valid") is not True
            or report.get("held_out_sources") != ["video7.mp4"] or report.get("manifest_hash") != manifest_hash):
        raise ValueError("Completion report is not a numerically valid completed video7-excluded candidate")
    if report.get("model_sha256") != model_hashes(model):
        raise ValueError("Completion report model hashes differ from the actual candidate")
    for name,key in (("frames.csv","frames_sha256"),("sources.csv","sources_sha256")):
        if report.get(key)!=digest(Path(reconstruction)/name):
            raise ValueError("Completion report sampled manifest differs from the training origin")
    solver = report.get("solver")
    solver = solver if isinstance(solver,dict) else {}
    if solver and solver.get("is_solution_usable") is not True:
        raise ValueError("Completion report declares an unusable solver result")
    termination = solver.get("termination_type")
    return dict(phase=report["phase"], termination_type=termination,
                is_solution_usable=solver.get("is_solution_usable"),
                solver_converged=isinstance(termination,str) and termination.split(".")[-1]=="CONVERGENCE",
                physical_calibration_verified=False, report_sha256=digest(path))


def lineage_gate(report_path, raw, manifest_hash):
    """Follow actual hash-bound checkpoints to fresh training-only GP, without loading models."""
    watched, visited, phases, expected_parents = {}, set(), [], {}
    raw=Path(raw)
    def local_path(value):
        value=str(value)
        if sys.platform=="win32" and re.match(r"^/mnt/[a-zA-Z]/",value):
            value=value[5].upper()+":"+value[6:]
        return Path(value).resolve()
    def check(path, expected=None):
        path=local_path(path)
        actual=watched.get(str(path))
        if actual is None:
            actual=digest(path);watched[str(path)]=actual
        if expected is not None and actual!=expected:
            raise ValueError(f"Candidate lineage hash changed: {path}")
        return actual
    current=local_path(report_path)
    while len(visited)<32:
        if current in visited:raise ValueError("Candidate lineage contains a cycle")
        visited.add(current);check(current)
        report=read_json(current)
        phase=report.get("phase")
        if (phase not in COMPLETED_PHASES or report.get("numerically_valid") is not True
                or report.get("held_out_sources")!=["video7.mp4"] or report.get("manifest_hash")!=manifest_hash):
            raise ValueError("Candidate lineage contains an incomplete or non-holdout checkpoint")
        phases.append(phase)
        declared=report.get("model_sha256",{})
        binaries=current.parent/"sparse/0"
        if (not {"cameras.bin","images.bin","points3D.bin"}<=set(declared)
                or set(declared)!={p.name for p in binaries.glob("*.bin")}):
            raise ValueError("Candidate lineage model inventory is incomplete")
        for name,sha in declared.items():check(binaries/name,sha)
        for name,key in (("frames.csv","frames_sha256"),("sources.csv","sources_sha256")):
            expected=report.get(key)
            if expected is None or check(raw/name)!=expected:
                raise ValueError("Candidate lineage changed the complete sampled manifest")
            check(current.parent/name,expected)
        if phase=="positioning_complete":
            if expected_parents:
                raise ValueError("Re-registration selection was not traced through its triangulation ancestor")
            partition=report.get("training_partition") or {}
            if (report.get("initialized_from_existing_model") is not False
                    or partition.get("manifest_hash")!=manifest_hash
                    or partition.get("held_out_sources")!=["video7.mp4"]
                    or set(partition.get("training_sources",[]))!=TRAINING_SOURCES
                    or partition.get("geometry_origin")!="fresh_training_only_global_mapping"):
                raise ValueError("Lineage does not end at declared fresh sixteen-source GP")
            source_hashes=report.get("source_file_sha256",{})
            by_name={PureWindowsPath(name).name:sha for name,sha in source_hashes.items()}
            if len(by_name)!=len(source_hashes) or set(by_name)!={"inputs.json","frames.csv","sources.csv","matching.complete","database.db"}:
                raise ValueError("Fresh GP is not bound to the complete raw training stage")
            for name,sha in by_name.items():check(raw/name,sha)
            return dict(fresh_training_origin_verified=True,fresh_gp_report=str(current),
                        phases=phases,file_sha256=watched)
        candidates=[]
        if isinstance(report.get("input_file_sha256"),dict):
            candidates.append(report["input_file_sha256"])
        # Older native triangulation/PnP stages kept immediate-input hashes in
        # their preparation/provenance sidecars. Bind those bytes explicitly too.
        for filename in ("provenance.json","prepared.json"):
            sidecar=current.parent/filename
            if not sidecar.is_file():continue
            data=read_json(sidecar)
            for key in ("input_file_sha256","source_file_sha256"):
                mapping=data.get(key)
                if isinstance(mapping,dict) and any(PureWindowsPath(p).name in COMPLETION_NAMES for p in mapping):
                    if data.get("manifest_hash")!=manifest_hash:
                        raise ValueError("Lineage sidecar belongs to a different training partition")
                    check(sidecar);candidates.append(mapping)
        if not candidates or any(c!=candidates[0] for c in candidates[1:]):
            raise ValueError("Immediate input lineage hashes are missing or inconsistent")
        inputs=candidates[0]
        parents=[local_path(p) for p in inputs if PureWindowsPath(p).name in COMPLETION_NAMES]
        normalized={str(local_path(p)):sha for p,sha in inputs.items()}
        if len(parents)==1:
            parent=parents[0]
        elif (phase=="reregistration_complete" and len(parents)==2
                and {p.name for p in parents}=={"retriangulation.json","refinement.json"}):
            # Native re-registration uses the triangulated model, while choosing
            # weak/unknown targets from that model's original joint ancestor.
            # Both input branches are real dependencies, not interchangeable parents.
            parent=next(p for p in parents if p.name=="retriangulation.json")
            selection=next(p for p in parents if p.name=="refinement.json")
            original=read_json(selection)
            prepared_path=parent.parent/"prepared.json"
            prepared=read_json(prepared_path);check(prepared_path)
            if (read_json(parent).get("phase")!="retriangulation_complete"
                    or original.get("phase")!="joint_complete"
                    or original.get("held_out_sources")!=["video7.mp4"]
                    or original.get("manifest_hash")!=manifest_hash
                    or prepared.get("manifest_hash")!=manifest_hash
                    or prepared.get("input_completion_sha256")!=normalized[str(selection)]
                    or (prepared.get("candidate") and local_path(prepared["candidate"])!=selection.parent)):
                raise ValueError("Re-registration selection is not the triangulation's original joint checkpoint")
            expected_parents[parent]=selection
        else:
            raise ValueError("Lineage requires one parent or the verified re-registration/selection pair")
        if current in expected_parents and parent!=expected_parents.pop(current):
            raise ValueError("Triangulation lineage does not lead to the declared original joint selection")
        if report.get("source_candidate") and local_path(report["source_candidate"])!=parent.parent:
            raise ValueError("Lineage source_candidate disagrees with its hashed completion marker")
        for dependency in parents:
            parent_report=read_json(dependency)
            required={str((dependency.parent/"sparse/0"/n).resolve()):sha for n,sha in parent_report.get("model_sha256",{}).items()}
            if not required or any(normalized.get(p)!=sha for p,sha in required.items()):
                raise ValueError("Lineage input hashes do not bind every preceding model geometry")
        for name,sha in inputs.items():check(name,sha)
        current=parent
    raise ValueError("Candidate lineage exceeds the supported checkpoint depth")


def calibration_metadata(info, reference, prior, prior_sha):
    info.pop("camera_model",None); info.pop("intrinsics",None)
    info.update(reference, query_camera=prior, query_camera_sha256=prior_sha,
                physical_calibration_verified=False,
                calibration_policy="Reference intrinsics belong to their recorded source. Query intrinsics use a separate fixed pre-video7 prior; fitted focal values are not physical calibration.")
    cameras = {c["camera_id"]:c for c in reference["reference_cameras"]}
    for source in info["training_sources"]:
        ident = reference["reference_camera_by_source"][source["file"]]
        source.update(reference_camera_id=ident, reference_camera=cameras[ident])


def verify_stage(stage, publication):
    previous.verify_stage(stage,publication)
    if digest(stage/"database.db")!=publication["raw_database_sha256"]:
        raise ValueError("Publication must retain the exact raw verification database snapshot")
    for name,sha in publication["origin_file_sha256"].items():
        if digest(stage/name)!=sha:
            raise ValueError(f"Publication training provenance changed: {name}")
    if digest(stage/"query_camera.json")!=publication["query_camera_sha256"]:
        raise ValueError("Publication query prior differs from the pre-holdout calibration")


def prepare(model, reconstruction, stage, publication):
    audit = stage/"publication_audit.json"
    if audit.exists():
        if read_json(audit).get("publication_input_sha256")!=publication["publication_input_sha256"]:
            raise ValueError("Existing publication belongs to different reviewed inputs")
        verify_stage(stage,publication)
        return
    if stage.exists() and any(stage.iterdir()):
        raise ValueError("Use a new empty publication stage; incomplete work is preserved")
    target = stage/"sparse/0"; target.mkdir(parents=True)
    for name in publication["model_file_sha256"]:
        shutil.copy2(model/name,target/name)
    for name in ("frames.csv","database.db",*publication["origin_file_sha256"]):
        shutil.copy2(reconstruction/name,stage/name)
    (stage/"images").mkdir()
    for name in publication["cache_input_hashes"]["sampled_image_sha256"]:
        src,dst = reconstruction/"images"/name,stage/"images"/name
        try:dst.hardlink_to(src)
        except OSError:shutil.copy2(src,dst)
    (stage/"query_camera.json").write_bytes(json_bytes(publication["query_camera"]))
    verify_stage(stage,publication)
    save_json(stage/"reviewed_candidate_audit.json",publication["independent_audit"])
    save_json(audit,publication)


def verify_frozen(stage, publication):
    seal = read_json(stage/"frozen_publication.json")
    if (seal.get("publication_input_sha256")!=publication["publication_input_sha256"]
            or seal.get("frozen_sha256")!=digest(stage/"frozen.json")):
        raise ValueError("Frozen metadata bytes changed after its publication seal; refusing resume/re-sign")
    info = read_json(stage/"frozen.json")
    if (info.get("publication_input_sha256")!=publication["publication_input_sha256"]
            or info.get("query_camera_sha256")!=publication["query_camera_sha256"]
            or info.get("reference_cameras")!=publication["reference_calibration"]["reference_cameras"]
            or info.get("reference_camera_by_source")!=publication["reference_calibration"]["reference_camera_by_source"]
            or info.get("held_out_sources")!=["video7.mp4"] or info.get("video7_is_training") is not False
            or "intrinsics" in info or "camera_model" in info):
        raise ValueError("Frozen metadata does not describe this split and separate reference/query calibration")
    if any(info.get(k) != publication[k] for k in ROUTE_METADATA_KEYS if k in publication):
        raise ValueError("Frozen road-source roles differ from the reviewed publication identity")
    return info


def seal_frozen(stage, publication):
    path=stage/"frozen_publication.json"
    if path.exists():raise FileExistsError("Frozen publication seal already exists; never re-sign metadata")
    save_json(path,dict(publication_input_sha256=publication["publication_input_sha256"],
                        frozen_sha256=digest(stage/"frozen.json")))


def freeze(stage, sources, hashes, publication):
    import pycolmap as pc
    from builder import multi_geometry
    verify_stage(stage,publication)
    if (stage/"frozen.json").exists() or (stage/"frozen_publication.json").exists():
        verify_frozen(stage,publication)
        return
    rec = pc.Reconstruction(stage/"sparse/0")
    records = read_manifest(stage/"frames.csv")
    geometry_gate(rec,records,sources)
    with closing(sqlite3.connect(stage/"database.db")) as db:
        pairs = db.execute("SELECT COUNT(*) FROM two_view_geometries WHERE rows>=15").fetchone()[0]
    info = multi_geometry._finish(rec,sources,records,stage,0,pairs,hashes=hashes,trajectory_check=True)
    # _finish has materialized plain metadata; no native model is needed below.
    del rec
    gc.collect()
    calibration_metadata(info,publication["reference_calibration"],publication["query_camera"],publication["query_camera_sha256"])
    info.update(publication_input_sha256=publication["publication_input_sha256"],
        reviewed_candidate_audit_sha256=publication["audit_sha256"],
        source_inventory_sha256=publication["inventory_sha256"], source_coverage=publication["source_coverage"],
        partial_coverage=publication["partial_coverage"], quarantined_intervals=[],
        held_out_sources=["video7.mp4"], held_out_video7=True, video7_is_training=False,
        held_out_sha256=publication["held_out_sha256"], independent_validation_performed=False,
        independent_validation_sources=[], raw_database_calibration=publication["database_calibration"],
        completed_solver=publication["completed_solver"], publication_audit=publication,
        coverage_warning="All 16 training recordings contribute localization geometry. Only declared route_sources contribute road observations. Missing observations and time gaps remain disconnected. This role selection is not a geometry repair or a free-space/coverage claim. Video7 is reserved for a subsequent independent online test.")
    info.update({k:publication[k] for k in ROUTE_METADATA_KEYS})
    save_json(stage/"frozen.json",info)
    seal_frozen(stage,publication)
    verify_stage(stage,publication)
    verify_frozen(stage,publication)


def assets(stage, output, publication, sources):
    import pycolmap as pc
    from builder.assets import build_assets
    from builder.route_network import build_network
    from phone_pair_tools.map_store import read_map
    from tracker.navigation_assets import resolve_query_camera
    ready = stage.parent/"runtime-ready"
    if ready.exists() or output.exists():
        raise FileExistsError("Runtime output/staging already exists; never overwrite maps")
    verify_stage(stage,publication); verify_frozen(stage,publication)
    rec = pc.Reconstruction(stage/"sparse/0")
    records = read_manifest(stage/"frames.csv")
    geometry_gate(rec,records,sources)
    # Builders load their own model. Do not retain a second full reconstruction.
    del rec
    gc.collect()
    build_assets(stage,ready)
    frozen_sha=read_json(stage/"frozen_publication.json")["frozen_sha256"]
    if digest(ready/"frozen.json")!=frozen_sha:
        raise ValueError("Exported frozen metadata differs from the sealed publication")
    graph,plan = build_network(stage,ready)
    # Reload only after both builders have returned; retain all final guards.
    rec = pc.Reconstruction(stage/"sparse/0")
    registered = {im.name for im in rec.images.values() if im.has_pose}
    if graph["map_coordinates_sha256"]!=digest(ready/"coordinates.json"):
        raise ValueError("Runtime graph coordinates hash mismatch")
    check = validate_route_network(graph,records,registered,reconstruction=rec,coordinates=read_json(ready/"coordinates.json"),
                                   route_sources=publication["route_sources"])
    del rec
    gc.collect()
    if graph["geometry_status"]!="passed" or graph["primary_source"]!="route_sample1.mp4":
        raise ValueError("Runtime geometry/destination gate failed; separate artifacts retained")
    if digest(ready/"query_camera.json")!=publication["query_camera_sha256"]:
        raise ValueError("Exported runtime changed or omitted the independent query prior")
    query = resolve_query_camera(ready/"sparse/0",map_dir=ready)
    if not np.array_equal(query.params,publication["query_camera"]["params"]):
        raise ValueError("Exported runtime query calibration changed")
    result = dict(check, component_count=graph["component_count"], initial_plan_reachable=plan["reachable"],
        initial_plan_reason=plan["reason"],initial_plan_cost=plan["cost"],
        partial_coverage=publication["partial_coverage"],training_sources=sorted(TRAINING_SOURCES),
        held_out_sources=["video7.mp4"],independent_validation_performed=False,
        query_camera_sha256=publication["query_camera_sha256"],frozen_sha256=frozen_sha,
        completed_solver=publication["completed_solver"],
        **{k:publication[k] for k in ROUTE_METADATA_KEYS},
        publication_input_sha256=publication["publication_input_sha256"],default_pointer_changed=False,
        caveat="A* reachability describes only the reconstructed walked graph; it does not establish free space or independent localization accuracy.")
    save_json(ready/"publication_result.json",result); save_json(stage/"publication_result.json",result)
    read_map(ready)
    verify_stage(stage,publication); verify_frozen(stage,publication)
    output.parent.mkdir(parents=True,exist_ok=True)
    ready.rename(output)
    print(json.dumps(dict(runtime=str(output),**result),ensure_ascii=False,indent=2),flush=True)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--through",choices=("check","prepare","freeze","assets"),default="check")
    parser.add_argument("--model",type=Path,required=True)
    parser.add_argument("--solve-report",type=Path,required=True,help="Actual completed refinement/group/positioning report")
    parser.add_argument("--reconstruction",type=Path,default=RAW)
    parser.add_argument("--inventory",type=Path,default=INVENTORY)
    parser.add_argument("--audit",type=Path,required=True)
    parser.add_argument("--reviewed-audit-sha256")
    parser.add_argument("--stage",type=Path,default=STAGE)
    parser.add_argument("--output",type=Path,default=OUTPUT)
    parser.add_argument("--route-source",action="append",help="Exact training filename contributing roads; repeat to override the default route_sample1..5 set. All 16 sources remain localization training.")
    args = parser.parse_args(argv)
    model,raw,stage,output = (p.resolve() for p in (args.model,args.reconstruction,args.stage,args.output))
    previous.paths_gate(model,raw,stage,output)
    for suffix in ("-wal","-journal"):
        sidecar=Path(str(raw/"database.db")+suffix)
        if sidecar.exists() and sidecar.stat().st_size:
            raise ValueError("Raw training database has an active sidecar; wait for all writers")
    initial_audit_sha,initial_inventory_sha=digest(args.audit),digest(args.inventory)
    initial_origin={name:digest(raw/name) for name in ORIGIN_FILES}
    independent = reviewed_audit_gate(model,raw/"frames.csv",args.audit,args.reviewed_audit_sha256,
                                     require_review=args.through!="check")
    # This existing training-origin validator checks all 4884 rows, raw feature
    # and JPEG fingerprints, matching completion, and actual training-only pairs.
    from position_holdout_20261204 import validate_input
    rows,inputs,matching,_ = validate_input(raw)
    records = read_manifest(raw/"frames.csv")
    identity_fields = {k:inputs[k] for k in ("records","sources","held_out_sources","held_out_sha256","calibration")}
    if signature(identity_fields)!=inputs["manifest_hash"]:
        raise ValueError("Guarded training partition identity changed")
    sources,hashes = source_gate(args.inventory,inputs,records)
    prior = query_prior(inputs)
    completed = completion_gate(args.solve_report,model,raw,inputs["manifest_hash"])
    lineage = lineage_gate(args.solve_report,raw,inputs["manifest_hash"])
    import cv2
    import pycolmap as pc
    cv2.setNumThreads(1); pc.logging.minloglevel=int(pc.logging.WARNING)
    rec = pc.Reconstruction(model)
    reference = reference_camera_gate(rec,records)
    database = database_gate(raw,rec,records,inputs["calibration"])
    checked = geometry_gate(rec,records,sources)
    road_roles = route_metadata(records, {im.name for im in rec.images.values() if im.has_pose}, args.route_source)
    # Everything derived from rec is now plain metadata, including role counts.
    del rec
    gc.collect()
    cache = cache_input_hashes(raw,records)
    if cache["feature_database_sha256"]!=matching["feature_fingerprint"]:
        raise ValueError("Modeled descriptors/indices differ from completed raw verification")
    identity = dict(model_file_sha256=model_hashes(model),manifest_sha256=digest(raw/"frames.csv"),
        inventory_sha256=digest(args.inventory),audit_sha256=digest(args.audit),
        modeling_manifest_hash=inputs["manifest_hash"],video_sha256=dict(zip([s.name for s in sources],hashes)),
        held_out_sha256=inputs["held_out_sha256"],raw_database_sha256=digest(raw/"database.db"),
        origin_file_sha256={name:digest(raw/name) for name in ORIGIN_FILES},cache_input_hashes=cache,
        completed_solver=completed,training_lineage=lineage,reference_calibration=reference,database_calibration=database,
        query_camera_sha256=hashlib.sha256(json_bytes(prior)).hexdigest(), **road_roles)
    if (identity["model_file_sha256"]!=independent["inputs"]["model_file_sha256"]
            or identity["manifest_sha256"]!=independent["inputs"]["manifest_sha256"]
            or identity["audit_sha256"]!=initial_audit_sha or identity["inventory_sha256"]!=initial_inventory_sha
            or identity["origin_file_sha256"]!=initial_origin
            or identity["raw_database_sha256"]!=matching["database_sha256"]
            or query_prior(read_json(raw/"inputs.json"))!=prior
            or digest(args.solve_report)!=completed["report_sha256"]):
        raise ValueError("Inputs changed during checking; wait for writers and repeat the audit")
    publication = dict(**identity,**checked,publication_input_sha256=signature(identity),query_camera=prior,
        independent_audit=independent,reviewed_audit_sha256=args.reviewed_audit_sha256,
        candidate_model=str(model),reconstruction=str(raw),held_out_sources=["video7.mp4"],
        independent_validation_performed=False,quarantines=[],default_pointer_changed=False)
    print(json.dumps(dict(passed=True,through=args.through,sampled=len(records),registered=checked["registered"],
        partial_coverage=checked["partial_coverage"],shared_intrinsics=reference["shared_intrinsics"],
        solver_converged=completed["solver_converged"],publication_input_sha256=publication["publication_input_sha256"],
        route_sources=publication["route_sources"],localization_source_count=len(publication["localization_sources"]),
        note="Geometry gates passed; no independent video7 validation or physical calibration is claimed."),indent=2),flush=True)
    if args.through=="check":return
    prepare(model,raw,stage,publication)
    if args.through=="prepare":return
    freeze(stage,sources,hashes,publication)
    if args.through=="assets":assets(stage,output,publication,sources)


if __name__=="__main__":main()
