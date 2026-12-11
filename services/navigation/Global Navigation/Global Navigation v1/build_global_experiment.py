"""Resumable, CPU-only RGB reconstruction experiment for a continuous office walk.

The staged images, database, and sparse geometry deliberately survive failures.
Coordinates are monocular map units, with no metric or floorplan claim.
"""
import argparse
import csv
import hashlib
import json
from pathlib import Path
import sqlite3
import sys
import time

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "app"))

import cv2
import pycolmap as pc
from builder.reference_geometry import save_json
from builder import multi_geometry as geometry


def read_records(stage):
    with (stage / "frames.csv").open(encoding="utf-8", newline="") as handle:
        return [(r["name"], int(r["frame"]), float(r["time"]), r["source"], int(r["source_id"]))
                for r in csv.DictReader(handle)]


def loop_diagnostics(stage, records, reconstruction):
    """Report distant-time geometric evidence without interpreting proximity as a corridor."""
    times = {r[0]: r[2] for r in records}
    registered = {im.image_id: im for im in reconstruction.images.values() if im.has_pose}
    landmarks = {image_id: {im.point2D(int(i)).point3D_id for i in im.get_observation_point2D_idxs()}
                 for image_id, im in registered.items()}
    pairs = []
    with sqlite3.connect(stage / "database.db") as db:
        names = dict(db.execute("SELECT image_id,name FROM images"))
        for pair_id, inliers in db.execute("SELECT pair_id,rows FROM two_view_geometries WHERE rows>=30"):
            a, b = divmod(pair_id, 2147483647)
            dt = abs(times[names[a]] - times[names[b]])
            if dt >= 9:
                pairs.append(dict(a=names[a], b=names[b], time_a=times[names[a]], time_b=times[names[b]],
                                  separation_s=dt, inliers=inliers,
                                  both_registered=a in registered and b in registered,
                                  shared_landmarks=len(landmarks.get(a, set()) & landmarks.get(b, set()))))
    shared = 0
    for point in reconstruction.points3D.values():
        if point.error < 0 or point.error > 3:
            continue
        observations = [registered[e.image_id].name for e in point.track.elements
                        if e.image_id in registered]
        observed_times = [times[name] for name in observations]
        if observed_times and max(observed_times) - min(observed_times) >= 9:
            shared += 1
    if pairs:
        with (stage / "verified_loop_pairs.csv").open("w", encoding="utf-8", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(pairs[0]))
            writer.writeheader()
            writer.writerows(pairs)
    info = dict(temporal_exclusion_s=9, verified_distant_pairs=len(pairs),
                registered_distant_pairs=sum(p["both_registered"] for p in pairs),
                distant_pairs_with_18_shared_landmarks=sum(p["shared_landmarks"] >= 18 for p in pairs),
                landmarks_observed_across_distant_times=shared,
                strongest_pairs=sorted(pairs, key=lambda p: (-p["shared_landmarks"], -p["inliers"]))[:100],
                interpretation="Geometric revisit evidence; not a traversability or metric accuracy guarantee")
    save_json(stage / "loop_diagnostics.json", info)
    return info


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("video", nargs="?", type=Path, default=ROOT / "videos/route_sample1.mp4")
    parser.add_argument("--stage", type=Path, default=ROOT / ".cache/route_sample1/reconstruction")
    parser.add_argument("--output", type=Path, default=ROOT / "map/route_sample1")
    parser.add_argument("--through", choices=("features", "matching", "geometry", "assets"), default="assets")
    args = parser.parse_args()
    source, stage, destination = args.video.resolve(), args.stage.resolve(), args.output.resolve()
    stage.mkdir(parents=True, exist_ok=True)
    cv2.setNumThreads(1)
    if not source.is_file():
        raise FileNotFoundError(source)
    with source.open("rb") as handle:
        digest = hashlib.file_digest(handle, "sha256").hexdigest()
    config = dict(video=str(source), sha256=digest, image_long_side=960,
                  max_sift_features=2800, camera="SIMPLE_PINHOLE", version=1)
    config_path = stage / "experiment.json"
    if config_path.exists() and json.loads(config_path.read_bytes()) != config:
        raise ValueError("Staged experiment belongs to different source or feature parameters")
    save_json(config_path, config)
    frames_marker = stage / "frames.complete"
    if not frames_marker.exists():
        if (stage / "images").exists():
            raise ValueError("Partial frame extraction exists. Preserve it and select a fresh stage directory.")
        records = geometry._collect_frames([source], stage)
        frames_marker.write_text(str(len(records)), encoding="ascii")
    else:
        records = read_records(stage)
    print(f"[global] {len(records)} staged images; duration {records[-1][2]:.2f}s", flush=True)
    if not (stage / "features.complete").exists():
        print("[global] Extracting CPU SIFT (six threads)", flush=True)
        geometry._extract(stage, max_num_features=2800)
        with sqlite3.connect(stage / "database.db") as db:
            count = db.execute("SELECT COUNT(*) FROM descriptors").fetchone()[0]
        if count != len(records):
            raise ValueError(f"Only {count}/{len(records)} images have descriptors")
        (stage / "features.complete").write_text(str(count), encoding="ascii")
    if args.through == "features":
        return
    if not (stage / "matching.complete").exists():
        pairfile = geometry._make_pairs(records, stage, query_stride=1, same_source_candidates=6,
                                        sequential_steps=(1, 2, 3, 4, 6, 8))
        geometry._match(stage, pairfile)
        (stage / "matching.complete").write_text("ok", encoding="ascii")
    if args.through == "matching":
        return
    if not (stage / "frozen.json").exists():
        reconstruction, informative, pairs = geometry._solve(stage, resume=True)
        geometry._finish(reconstruction, [source], records, stage, informative, pairs, hashes=[digest])
    else:
        reconstruction = pc.Reconstruction(stage / "sparse/0")
    from builder.trajectory_quality import trajectory_diagnostics, require_continuous_trajectory
    quality = trajectory_diagnostics(reconstruction, records)
    save_json(stage / "trajectory_quality.json", quality)
    require_continuous_trajectory(quality)
    evidence = loop_diagnostics(stage, records, reconstruction)
    print(f"[global] Distant verified pairs: {evidence['registered_distant_pairs']}; "
          f"shared landmarks: {evidence['landmarks_observed_across_distant_times']}", flush=True)
    if args.through == "geometry":
        return
    from builder.assets import build_assets
    from phone_pair_tools.map_store import read_map
    if not destination.exists():
        build_assets(stage, destination)
    read_map(destination)
    print(f"[global] Runtime map validated: {destination}", flush=True)


if __name__ == "__main__":
    started = time.monotonic()
    try:
        main()
    finally:
        print(f"[global] Elapsed {time.monotonic()-started:.1f}s; staged files preserved", flush=True)
