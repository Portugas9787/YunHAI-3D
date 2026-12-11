"""Resume a two-recording experiment while retaining all earlier evidence."""
import argparse
from collections import Counter
import csv
import hashlib
import json
from pathlib import Path
import shutil
import sqlite3
import sys
import time

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "app"))

import av
import cv2
import pycolmap as pc
from builder import multi_geometry as geometry
from builder.reference_geometry import focal_prior, save_json
from builder.trajectory_quality import trajectory_diagnostics, require_continuous_trajectory

BASE = ROOT / ".cache/route_sample1/loop-refinement"
STAGE = ROOT / ".cache/route_samples_merged/reconstruction"
SOURCES = [ROOT / "videos/route_sample1.mp4", ROOT / "videos/route_sample2.mp4"]


def records_from(stage):
    with (stage / "frames.csv").open(encoding="utf-8", newline="") as handle:
        return [(r["name"], int(r["frame"]), float(r["time"]), r["source"], int(r["source_id"]))
                for r in csv.DictReader(handle)]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--through", choices=("features", "matching", "geometry", "assets"), default="geometry")
    parser.add_argument("--output", type=Path, default=ROOT / "map/route_samples_merged")
    args = parser.parse_args()
    STAGE.mkdir(parents=True, exist_ok=True)
    cv2.setNumThreads(1)
    metadata = []
    for source in SOURCES:
        with av.open(str(source)) as clip:
            stream = clip.streams.video[0]
            frame = next(clip.decode(stream))
            metadata.append(dict(file=source.name, width=stream.width, height=stream.height,
                                 rotation=frame.rotation, fps=float(stream.average_rate),
                                 duration_s=float(stream.duration * stream.time_base)))
    if any((m["width"], m["height"], m["rotation"]) !=
           (metadata[0]["width"], metadata[0]["height"], metadata[0]["rotation"]) for m in metadata):
        raise ValueError("Recordings differ in resolution/rotation; calibrate their cameras before merging")
    save_json(STAGE / "video_metadata.json", metadata)
    hashes = geometry._source_hashes(SOURCES)
    config = dict(sources=[str(p) for p in SOURCES], sha256=hashes,
                  reused_stage=str(BASE), camera_check="independent fundamental-matrix focal estimates")
    config_file = STAGE / "experiment.json"
    if config_file.exists() and json.loads(config_file.read_bytes()) != config:
        raise ValueError("The merged stage belongs to different input recordings")
    save_json(config_file, config)
    if not (STAGE / "database.db").exists():
        with sqlite3.connect(BASE / "database.db") as db:
            if db.execute("PRAGMA wal_checkpoint(TRUNCATE)").fetchone()[0]:
                raise RuntimeError("Original database has uncommitted pages")
        shutil.copy2(BASE / "database.db", STAGE / "database.db")
        shutil.copy2(BASE / "frames.csv", STAGE / "frames.csv")
    (STAGE / "images").mkdir(exist_ok=True)
    for image in (BASE / "images").iterdir():
        destination = STAGE / "images" / image.name
        if not destination.exists():
            shutil.copy2(image, destination)
    if not (STAGE / "frames.complete").exists():
        if (STAGE / "frames.started").exists():
            raise ValueError("Partial new-video extraction retained; use a fresh stage before retrying")
        (STAGE / "frames.started").write_text("sampling second recording", encoding="ascii")
        new_records = geometry._collect_frames([SOURCES[1]], STAGE, source_id_offset=1, append=True)
        (STAGE / "frames.complete").write_text(str(len(new_records)), encoding="ascii")
    records = records_from(STAGE)
    print(f"[merge] Staged frame counts {dict(Counter(r[4] for r in records))}", flush=True)
    with pc.Database.open(STAGE / "database.db") as db:
        cameras = db.read_all_cameras()
        if len(cameras) != 1:
            raise ValueError("Unexpected camera count in the reusable feature database")
        camera = cameras[0]
        if not (STAGE / "matching.complete").exists():
            camera.has_prior_focal_length = False
            db.update_camera(camera)
        camera_id = camera.camera_id
    if not (STAGE / "features.complete").exists():
        geometry._extract(STAGE, max_num_features=2800, existing_camera_id=camera_id)
        with sqlite3.connect(STAGE / "database.db") as db:
            count = db.execute("SELECT COUNT(*) FROM descriptors").fetchone()[0]
        if count != len(records):
            raise ValueError(f"Feature coverage {count}/{len(records)}")
        (STAGE / "features.complete").write_text(str(count), encoding="ascii")
    if args.through == "features":
        return
    if not (STAGE / "matching.complete").exists():
        pairfile = geometry._make_pairs(records, STAGE, query_stride=1, same_source_candidates=6,
                                        sequential_steps=(1, 2, 3, 4, 6, 8),
                                        cross_source_candidates=4, ensure_cross_source=True)
        geometry._match(STAGE, pairfile)
        (STAGE / "matching.complete").write_text("ok", encoding="ascii")
    with sqlite3.connect(STAGE / "database.db") as db:
        image_ids = {source_id: {i for i, name in db.execute("SELECT image_id,name FROM images")
                                if name.startswith(f"s{source_id:03d}_")} for source_id in (0, 1)}
    focal_checks = []
    for source_id in (0, 1):
        focal, informative = focal_prior(STAGE / "database.db", image_ids=image_ids[source_id])
        focal_checks.append(dict(source=SOURCES[source_id].name, focal_px=focal, informative_pairs=informative))
    ratio = max(c["focal_px"] for c in focal_checks) / min(c["focal_px"] for c in focal_checks)
    compatibility = dict(estimates=focal_checks, focal_ratio=ratio,
                         compatible=all(c["informative_pairs"] >= 8 for c in focal_checks) and ratio < 1.12,
                         interpretation="RGB self-calibration consistency, not physical lens certification")
    save_json(STAGE / "camera_compatibility.json", compatibility)
    print(f"[merge] Independent camera check: {compatibility}", flush=True)
    if not compatibility["compatible"]:
        raise ValueError("Independent focal estimates do not establish a compatible shared camera")
    if args.through == "matching":
        return
    if not (STAGE / "frozen.json").exists():
        rec, informative, pairs = geometry._solve(STAGE, resume=True)
        quality = trajectory_diagnostics(rec, records)
        save_json(STAGE / "trajectory_quality.json", quality)
        print(json.dumps(quality, indent=2), flush=True)
        geometry._finish(rec, SOURCES, records, STAGE, informative, pairs,
                         hashes=hashes, trajectory_check=True)
    else:
        rec = pc.Reconstruction(STAGE / "sparse/0")
    quality = trajectory_diagnostics(rec, records)
    save_json(STAGE / "trajectory_quality.json", quality)
    require_continuous_trajectory(quality)
    if args.through == "geometry":
        return
    from builder.assets import build_assets
    from phone_pair_tools.map_store import read_map
    destination = args.output.resolve()
    if not destination.exists():
        build_assets(STAGE, destination)
    read_map(destination)
    print(f"[merge] Runtime assets ready for roadgraph validation: {destination}", flush=True)


if __name__ == "__main__":
    started = time.monotonic()
    try:
        main()
    finally:
        print(f"[merge] Elapsed {time.monotonic()-started:.1f}s; stages preserved", flush=True)
