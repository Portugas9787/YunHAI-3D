"""Append route_sample1 to a quarantined copy of the existing geometric map."""
import argparse
import csv
import hashlib
import json
from pathlib import Path
import shutil
import sqlite3
import sys
import time

ROOT = Path(__file__).resolve().parent
WORKSPACE = ROOT.parents[4]
BASE = WORKSPACE / "maps/all_recordings_tv_pillar_v7"
NEW = ROOT / ".cache/route_sample1/reconstruction"
STAGE = ROOT / ".cache/anchor_route_sample1/reconstruction"
ANCHOR = STAGE / "anchor"
sys.path.insert(0, str(ROOT / "app"))

import cv2
import numpy as np
import pycolmap as pc
from builder.reference_geometry import save_json
from builder import multi_geometry as geometry
from builder.trajectory_quality import trajectory_diagnostics, require_continuous_trajectory


def rows(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def write_rows(path, records):
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(records[0]))
        writer.writeheader()
        writer.writerows(records)


def prepare():
    STAGE.mkdir(parents=True, exist_ok=True)
    if (STAGE / "prepared.complete").exists():
        return
    print("[anchor] Copying database; all canonical inputs remain read-only", flush=True)
    if not (STAGE / "database.db").exists():
        with sqlite3.connect((BASE / "database.db").as_uri() + "?mode=ro", uri=True) as src:
            with sqlite3.connect(STAGE / "database.db") as out:
                src.backup(out)
    old_rows = [r for r in rows(BASE / "sources.csv") if r["source"] != "map_pillar.mp4"]
    new_rows = rows(NEW / "frames.csv")
    old_sources = list(dict.fromkeys(r["source"] for r in old_rows))
    for r in old_rows:
        r["source_id"] = old_sources.index(r["source"])
    for r in new_rows:
        r["source_id"] = len(old_sources)
    records = old_rows + new_rows
    write_rows(STAGE / "frames.csv", records)
    write_rows(STAGE / "sources.csv", records)
    write_rows(STAGE / "new_sources.csv", new_rows)
    (STAGE / "images").mkdir(exist_ok=True)
    for source, records_to_copy in ((BASE, old_rows), (NEW, new_rows)):
        for r in records_to_copy:
            target = STAGE / "images" / r["name"]
            if not target.exists():
                shutil.copy2(source / "images" / r["name"], target)
    model = pc.Reconstruction(BASE / "sparse/0")
    excluded = [im.image_id for im in model.images.values() if im.has_pose and im.name.startswith("pl_")]
    original_count, original_points = model.num_reg_images(), model.num_points3D()
    for image_id in excluded:
        model.deregister_frame(model.image(image_id).frame_id)
    for point_id in list(model.points3D):
        if model.point3D(point_id).track.length() < 2:
            model.delete_point3D(point_id)
    assert model.is_valid()
    anchor_model = ANCHOR / "sparse/0"
    anchor_model.mkdir(parents=True, exist_ok=True)
    model.write(anchor_model)
    if (BASE / "sparse/0/vertical.json").exists():
        shutil.copy2(BASE / "sparse/0/vertical.json", anchor_model / "vertical.json")
    # Assign new IDs explicitly: source descriptors were computed at the same 960x540 resolution.
    with sqlite3.connect((NEW / "database.db").as_uri() + "?mode=ro", uri=True) as src:
        with sqlite3.connect(STAGE / "database.db") as dest:
            known = {name: i for i, name in dest.execute("SELECT image_id,name FROM images")}
            source_ids = {name: i for i, name in src.execute("SELECT image_id,name FROM images")}
            maximum = dest.execute("SELECT MAX(image_id) FROM images").fetchone()[0]
            frame_maximum = dest.execute("SELECT MAX(frame_id) FROM frames").fetchone()[0]
            for index, r in enumerate(new_rows, 1):
                if r["name"] in known:
                    continue
                image_id, frame_id = maximum + index, frame_maximum + index
                original_id = source_ids[r["name"]]
                dest.execute("INSERT INTO images VALUES(?,?,?)", (image_id, r["name"], 1))
                dest.execute("INSERT INTO frames VALUES(?,?)", (frame_id, 1))
                dest.execute("INSERT INTO frame_data VALUES(?,?,?,?)", (frame_id, image_id, 1, 0))
                kp = src.execute("SELECT rows,cols,data FROM keypoints WHERE image_id=?", (original_id,)).fetchone()
                desc = src.execute("SELECT type,rows,cols,data FROM descriptors WHERE image_id=?", (original_id,)).fetchone()
                dest.execute("INSERT INTO keypoints VALUES(?,?,?,?)", (image_id, *kp))
                dest.execute("INSERT INTO descriptors VALUES(?,?,?,?,?)", (image_id, *desc))
            if list(dest.execute("PRAGMA foreign_key_check")):
                raise ValueError("Imported feature rows violate database references")
    audit = dict(base=str(BASE), base_frozen_sha256=hashlib.sha256((BASE / "frozen.json").read_bytes()).hexdigest(),
                 excluded_source="map_pillar.mp4", exclusion_reason="audited pose discontinuity at 30.815-31.015 s",
                 excluded_registered_views=len(excluded), original_registered=original_count,
                 anchor_registered=model.num_reg_images(), original_points=original_points,
                 anchor_points=model.num_points3D(), new_source="route_sample1.mp4", new_sampled=len(new_rows),
                 independent_source_not_used="route_sample2.mp4", video7_is_training=True,
                 camera_model="SIMPLE_PINHOLE", camera_id=1,
                 intrinsics=next(iter(model.cameras.values())).params.tolist())
    save_json(STAGE / "anchor_provenance.json", audit)
    (STAGE / "prepared.complete").write_text("ready", encoding="ascii")
    print(json.dumps(audit, indent=2), flush=True)


def match():
    if (STAGE / "matching.complete").exists():
        return
    anchor = pc.Reconstruction(ANCHOR / "sparse/0")
    registered = {im.name for im in anchor.images.values() if im.has_pose}
    del anchor
    all_rows = rows(STAGE / "frames.csv")
    new_rows = rows(STAGE / "new_sources.csv")
    # Retrieval uses one old-map pool. A disjoint synthetic time offset only
    # diversifies candidates; actual source timestamps remain untouched in CSV.
    old_rows = [r for r in all_rows if r["name"] in registered]
    source_order = list(dict.fromkeys(r["source"] for r in old_rows))
    selected, last = [], {}
    for r in old_rows:
        t = float(r["time"])
        if t - last.get(r["source"], -100.) < .4:
            continue
        last[r["source"]] = t
        selected.append((r["name"], int(r["frame"]), t + 10000 * source_order.index(r["source"]), r["source"], 1))
    old_count = len(selected)
    selected.extend((r["name"], int(r["frame"]), float(r["time"]), r["source"], 0) for r in new_rows)
    pairfile = geometry._make_pairs(selected, STAGE, query_indices=range(old_count, len(selected)),
                                    same_source_candidates=0, cross_source_candidates=6,
                                    ensure_cross_source=True, sequential_steps=())
    pairs = {tuple(sorted(line.split())) for line in pairfile.read_text(encoding="utf-8").splitlines()}
    for i, row in enumerate(new_rows):
        for step in (1, 2, 4, 8):
            if i + step < len(new_rows):
                pairs.add(tuple(sorted((row["name"], new_rows[i + step]["name"]))))
    initial_count = len(pairs)
    previous = ROOT / ".cache/route_sample1/loop-refinement/database.db"
    if not previous.exists():
        previous = NEW / "database.db"
    new_times = {r["name"]: float(r["time"]) for r in new_rows}
    recovered = set()
    with sqlite3.connect(previous.as_uri() + "?mode=ro", uri=True) as sql:
        names = dict(sql.execute("SELECT image_id,name FROM images"))
        for pair_id, in sql.execute("SELECT pair_id FROM two_view_geometries WHERE rows>=15"):
            a, b = names[pair_id // 2147483647], names[pair_id % 2147483647]
            if a in new_times and b in new_times:
                recovered.add(tuple(sorted((a, b))))
    additional = recovered - pairs
    pairs.update(recovered)
    pairfile.write_text("".join(f"{a} {b}\n" for a,b in sorted(pairs)), encoding="utf-8")
    with sqlite3.connect(STAGE / "database.db") as sql:
        ids = {name: image_id for image_id, name in sql.execute("SELECT image_id,name FROM images")}
        attempted = {r[0] for r in sql.execute("SELECT pair_id FROM two_view_geometries")}
    pending = [(a,b) for a,b in sorted(pairs)
               if min(ids[a],ids[b]) * 2147483647 + max(ids[a],ids[b]) not in attempted]
    pending_file = STAGE / "pending_pairs.txt"
    pending_file.write_text("".join(f"{a} {b}\n" for a,b in pending), encoding="utf-8")
    save_json(STAGE / "matching_audit.json", dict(initial_pairs=initial_count,
              retained_previous_verified_pairs=len(recovered), extra_pairs=len(additional),
              extra_revisit_pairs_over_9s=sum(abs(new_times[a]-new_times[b])>9 for a,b in additional),
              total_pairs=len(pairs), already_attempted=len(pairs)-len(pending), pending=len(pending),
              prior_evidence_database=str(previous), old_retrieval_views=old_count))
    print(f"[anchor] Matching {len(pending)} pending of {len(pairs)} bounded pairs; "
          f"retained {len(recovered)} previous verified source1 pairs ({len(additional)} additional)", flush=True)
    if pending:
        geometry._match(STAGE, pending_file)
    (STAGE / "matching.complete").write_text(str(len(pairs)), encoding="ascii")


def solve():
    if (STAGE / "registration_audit.json").exists():
        return
    anchor = pc.Reconstruction(ANCHOR / "sparse/0")
    old_images = {im.image_id: im for im in anchor.images.values() if im.has_pose}
    new_rows = rows(STAGE / "new_sources.csv")
    opts = pc.IncrementalPipelineOptions()
    opts.num_threads = opts.mapper.num_threads = 6
    opts.random_seed = opts.mapper.random_seed = 71
    opts.fix_existing_frames = opts.mapper.fix_existing_frames = True
    opts.multiple_models = False
    opts.ba_use_gpu = False
    opts.extract_colors = False
    opts.ba_refine_focal_length = opts.ba_refine_principal_point = opts.ba_refine_extra_params = False
    opts.mapper.abs_pose_refine_focal_length = opts.mapper.abs_pose_refine_extra_params = False
    opts.mapper.abs_pose_min_num_inliers = 24
    opts.mapper.abs_pose_max_error = 5.
    opts.ba_local_max_num_iterations = 25
    opts.ba_local_max_refinements = 1
    opts.ba_global_max_num_iterations = 26
    opts.ba_global_max_refinements = 1
    opts.ba_global_frames_ratio = 1.5
    opts.ba_global_points_ratio = 1.7
    opts.structure_less_registration_fallback = False
    opts.image_names = {im.name for im in old_images.values()} | {r["name"] for r in new_rows}
    output = STAGE / "incremental"
    output.mkdir(exist_ok=True)
    count = 0
    started = time.monotonic()
    def progress():
        nonlocal count
        count += 1
        if count % 25 == 0:
            print(f"[anchor] Registered {count} new-view events in {time.monotonic()-started:.0f}s", flush=True)
    print(f"[anchor] Registering 504 new frames with {len(old_images)} old camera poses fixed", flush=True)
    models = pc.incremental_mapping(STAGE / "database.db", STAGE / "images", output,
                                    options=opts, input_path=ANCHOR / "sparse/0", next_image_callback=progress)
    if not models:
        raise RuntimeError("No anchored registration model returned")
    rec = max(models.values(), key=lambda m: m.num_reg_images())
    delta = max(float(np.abs(im.cam_from_world().matrix() - rec.image(i).cam_from_world().matrix()).max())
                for i, im in old_images.items())
    if delta > 1e-7:
        raise ValueError(f"An original camera moved during anchored registration: {delta}")
    if any(im.has_pose and im.name.startswith("pl_") for im in rec.images.values()):
        raise ValueError("Quarantined pillar views were registered")
    old_xyz = {pid: point.xyz.copy() for pid,point in anchor.points3D.items()}
    shifts = [float(np.linalg.norm(rec.point3D(pid).xyz - xyz)) for pid,xyz in old_xyz.items()
              if pid in rec.points3D]
    old_centers = np.stack([im.projection_center() for im in old_images.values()])
    extent = float(np.ptp(old_centers, axis=0).max())
    names = {im.name for im in rec.images.values() if im.has_pose}
    new_registered = [r for r in new_rows if r["name"] in names]
    new_records = [(r["name"], int(r["frame"]), float(r["time"]), r["source"], int(r["source_id"])) for r in new_rows]
    quality = trajectory_diagnostics(rec, new_records) if len(new_registered) >= 3 else None
    direct = []
    for r in new_registered:
        im = rec.find_image_with_name(r["name"])
        direct.append(sum(im.point2D(int(i)).point3D_id in old_xyz for i in im.get_observation_point2D_idxs()))
    audit = dict(base_registered=len(old_images), registered=rec.num_reg_images(),
                 new_registered=len(new_registered), new_sampled=len(new_rows), landmarks=rec.num_points3D(),
                 mean_reprojection_px=rec.compute_mean_reprojection_error(), maximum_old_camera_matrix_change=delta,
                 original_point_ids=len(old_xyz), retained_original_point_ids=len(shifts),
                 original_point_displacement_p50_p95_p99_max=np.percentile(shifts, [50,95,99,100]).tolist(),
                 original_camera_extent=extent, new_direct_original_landmarks_p10_p50_p90=np.percentile(direct,[10,50,90]).tolist() if direct else [],
                 new_views_without_direct_original_landmarks=sum(n==0 for n in direct), new_trajectory=quality,
                 route_video="route_sample1.mp4", held_out_video="route_sample2.mp4",
                 excluded_source="map_pillar.mp4", old_point_policy="coherent optimized XYZ retained; original canonical model untouched")
    final = STAGE / "sparse/0"
    final.mkdir(parents=True, exist_ok=True)
    rec.write(final)
    shutil.copy2(ANCHOR / "sparse/0/vertical.json", final / "vertical.json")
    save_json(STAGE / "registration_audit.json", audit)
    print(json.dumps(audit, indent=2), flush=True)


def freeze():
    """Put the new route first in provenance without changing any image IDs."""
    if (STAGE / "frozen.json").exists():
        return
    audit = json.loads((STAGE / "registration_audit.json").read_text(encoding="utf-8"))
    require_continuous_trajectory(audit["new_trajectory"])
    if audit["new_trajectory"]["block_scale_warning"]:
        raise ValueError("Block-scale warning requires review before publication")
    records = rows(STAGE / "frames.csv")
    source_order = ["route_sample1.mp4"] + list(dict.fromkeys(
        r["source"] for r in records if r["source"] != "route_sample1.mp4"))
    for r in records:
        r["source_id"] = source_order.index(r["source"])
    records.sort(key=lambda r: (int(r["source_id"]), float(r["time"])))
    write_rows(STAGE / "frames.csv", records)
    write_rows(STAGE / "sources.csv", records)
    write_rows(STAGE / "new_sources.csv", [r for r in records if r["source_id"] == 0])
    old_frozen = json.loads((BASE / "frozen.json").read_text(encoding="utf-8"))
    old_training = {r["file"]: r for r in old_frozen["training_sources"]}
    sources = [ROOT / "videos/route_sample1.mp4"] + [
        WORKSPACE / old_training[name]["relative_path"] for name in source_order[1:]]
    if any(not source.is_file() for source in sources):
        raise FileNotFoundError("A provenance source video is missing")
    hashes = geometry._source_hashes(sources[:1]) + [old_training[name]["sha256"] for name in source_order[1:]]
    rec = pc.Reconstruction(STAGE / "sparse/0")
    tuples = [(r["name"], int(r["frame"]), float(r["time"]), r["source"], int(r["source_id"])) for r in records]
    with sqlite3.connect(STAGE / "database.db") as db:
        verified = db.execute("SELECT COUNT(*) FROM two_view_geometries WHERE rows>=15").fetchone()[0]
    info = geometry._finish(rec, sources, tuples, STAGE, 0, verified,
                            hashes=hashes, trajectory_check=True)
    provenance = json.loads((STAGE / "anchor_provenance.json").read_text(encoding="utf-8"))
    info.update(anchor_provenance=provenance, anchor_registration_audit=audit,
                excluded_training_sources=[dict(file="map_pillar.mp4", used_views=0,
                    sampled=291, reason=provenance["exclusion_reason"])],
                independent_validation_sources=["route_sample2.mp4"], video7_is_training=True)
    save_json(STAGE / "frozen.json", info)
    print("[anchor] Frozen source1-first provenance; route2 remains independent", flush=True)


def assets():
    from builder.assets import build_assets
    from builder.route_network import build_network
    output = ROOT / "map/anchor_route1"
    build_assets(STAGE, output)
    print(f"[anchor] Runtime assets ready: {output}", flush=True)
    build_network(STAGE, output)
    print(f"[anchor] Network checks ready: {output}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--through", choices=("prepare", "matching", "solve", "freeze", "assets"), default="prepare")
    args = parser.parse_args()
    cv2.setNumThreads(1)
    pc.logging.minloglevel = int(pc.logging.WARNING)
    prepare()
    if args.through == "prepare":
        return
    match()
    if args.through == "matching":
        return
    solve()
    if args.through == "solve":
        return
    freeze()
    if args.through == "assets":
        assets()


if __name__ == "__main__":
    started = time.monotonic()
    try:
        main()
    finally:
        print(f"[anchor] Elapsed {time.monotonic()-started:.1f}s; canonical inputs preserved", flush=True)
