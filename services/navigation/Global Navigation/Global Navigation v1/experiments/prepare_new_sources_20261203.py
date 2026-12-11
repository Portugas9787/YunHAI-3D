"""Prepare only route_sample3/4/5 RGB keyframes and CPU SIFT features.

All generated files stay in .cache/all_videos_20261203/new_sources. Existing
source1/2 features, geometry, runtime maps, and the default pointer are untouched.
"""
import csv
import hashlib
import json
import os
from pathlib import Path
import sqlite3
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
STAGE = ROOT / ".cache/all_videos_20261203/new_sources"
SOURCES = [ROOT / "videos" / f"route_sample{i}.mp4" for i in (3, 4, 5)]
sys.path.insert(0, str(ROOT / "app"))
os.environ.setdefault("OMP_NUM_THREADS", "2")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "2")

import av
import cv2
import numpy as np
import pycolmap as pc
from PIL import Image, ImageDraw
from builder.multi_geometry import _collect_frames


def save_json(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2), encoding="utf-8")


def read_rows(path):
    with path.open(encoding="utf-8-sig", newline="") as handle:
        return list(csv.DictReader(handle))


def write_rows(path, rows):
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def source_metadata(path, source_id):
    with path.open("rb") as handle:
        sha = hashlib.file_digest(handle, "sha256").hexdigest()
    with av.open(str(path)) as clip:
        stream = clip.streams.video[0]
        stream.codec_context.thread_count = 2
        first = next(clip.decode(stream))
        tags = {key: value for key, value in {**clip.metadata, **stream.metadata}.items()
                if any(term in key.lower() for term in
                       ("model", "make", "lens", "focal", "rotation", "rotate", "software", "stabili", "crop"))}
        return dict(file=path.name, path=str(path), sha256=sha, bytes=path.stat().st_size,
                    source_id=source_id, name_prefix=f"s{source_id:03d}_", camera_id=source_id + 1,
                    duration_s=float(stream.duration * stream.time_base),
                    frames=stream.frames, width=stream.codec_context.width,
                    height=stream.codec_context.height, average_rate=str(stream.average_rate),
                    base_rate=str(stream.base_rate), time_base_num=stream.time_base.numerator,
                    time_base_den=stream.time_base.denominator, first_pts=first.pts,
                    rotation=first.rotation, codec=stream.codec_context.name,
                    pixel_format=stream.codec_context.format.name,
                    sample_aspect_ratio=str(stream.sample_aspect_ratio), calibration_tags=tags)


def check_names():
    collisions = []
    for manifest in (ROOT / ".cache").rglob("frames.csv"):
        if STAGE in manifest.parents:
            continue
        for row in read_rows(manifest):
            if row.get("name", "").startswith(("s002_", "s003_", "s004_")):
                collisions.append(dict(manifest=str(manifest), name=row["name"]))
                break
    prior = ROOT / ".cache/anchor_route_samples/reconstruction/database.db"
    with sqlite3.connect(prior.as_uri() + "?mode=ro", uri=True) as db:
        collisions.extend(dict(database=str(prior), name=row[0]) for row in db.execute(
            "SELECT name FROM images WHERE name GLOB 's00[234]_*' LIMIT 10"))
    if collisions:
        raise ValueError(f"New names collide with existing cache: {collisions}")
    return dict(checked_prior_database=str(prior), checked_cache_frame_manifests=True, collisions=[])


def sample(metadata):
    if (STAGE / "sampling.complete").exists():
        return read_rows(STAGE / "frames.csv")
    if (STAGE / "images").exists():
        raise RuntimeError("Incomplete sampling exists; inspect it before restarting, no files were erased.")
    _collect_frames(SOURCES, STAGE, source_id_offset=2)
    rows = read_rows(STAGE / "frames.csv")
    by_source = {row["file"]: row for row in metadata}
    for row in rows:
        meta = by_source[row["source"]]
        pts_offset = float(row["time"]) * meta["time_base_den"] / meta["time_base_num"]
        if abs(pts_offset - round(pts_offset)) > 1e-7:
            raise ValueError(f"Timestamp cannot be represented in original time base: {row}")
        pts = meta["first_pts"] + round(pts_offset)
        row.update(original_pts=pts, time_base_num=meta["time_base_num"],
                   time_base_den=meta["time_base_den"],
                   original_time=pts * meta["time_base_num"] / meta["time_base_den"])
    write_rows(STAGE / "frames.csv", rows)
    write_rows(STAGE / "sources.csv", rows)
    (STAGE / "sampling.complete").write_text("complete\n", encoding="ascii")
    return rows


def contact_sheet(rows):
    # Fifteen time-spaced views per source, labelled with original frame/time.
    tile_w, tile_h = 320, 204
    canvas = Image.new("RGB", (tile_w * 5, tile_h * 9), "#151922")
    draw = ImageDraw.Draw(canvas)
    tiles = []
    for source_index, source in enumerate(SOURCES):
        subset = [row for row in rows if row["source"] == source.name]
        times = np.array([float(row["time"]) for row in subset])
        chosen = [int(np.argmin(abs(times - t))) for t in np.linspace(times[0], times[-1], 15)]
        for index, selection in enumerate(chosen):
            row = subset[selection]
            x = index % 5 * tile_w
            y = (source_index * 3 + index // 5) * tile_h
            with Image.open(STAGE / "images" / row["name"]) as frame:
                frame.thumbnail((tile_w, 180))
                canvas.paste(frame, (x, y))
            caption = f"route{source_index + 3}  {float(row['time']):.3f}s  frame {row['frame']}"
            draw.text((x + 5, y + 183), caption, fill="white")
            tiles.append(dict(source=row["source"], name=row["name"], frame=int(row["frame"]),
                              time=float(row["time"]), column=index % 5, row=source_index * 3 + index // 5))
    canvas.save(STAGE / "contactsheet.jpg", quality=91)
    save_json(STAGE / "contactsheet.json", tiles)


def extract(rows, metadata):
    opts = pc.FeatureExtractionOptions()
    opts.num_threads = 2
    opts.sift.first_octave = -1
    opts.sift.max_num_features = 2800
    pc.logging.minloglevel = int(pc.logging.WARNING)
    database = STAGE / "database.db"
    for meta in metadata:
        names = [row["name"] for row in rows if row["source"] == meta["file"]]
        with Image.open(STAGE / "images" / names[0]) as image:
            width, height = image.size
        with pc.Database.open(database) as db:
            existing = {camera.camera_id: camera for camera in db.read_all_cameras()}
            if meta["camera_id"] not in existing:
                # Provisional seed only, deliberately separate per recording.
                camera = pc.Camera(camera_id=meta["camera_id"], model="SIMPLE_PINHOLE",
                                   width=width, height=height,
                                   params=[856.7547169811321 * width / 960, width / 2, height / 2])
                db.write_camera(camera, use_camera_id=True)
        reader = pc.ImageReaderOptions()
        reader.camera_model = "SIMPLE_PINHOLE"
        reader.existing_camera_id = meta["camera_id"]
        start = time.monotonic()
        print(f"[new] SIFT {meta['file']}: {len(names)} images, CPU threads=2", flush=True)
        pc.extract_features(database, STAGE / "images", image_names=names,
                            camera_mode=pc.CameraMode.SINGLE, reader_options=reader,
                            extraction_options=opts, device=pc.Device.cpu)
        print(f"[new] SIFT completed {meta['file']} in {time.monotonic()-start:.1f}s", flush=True)


def audit(rows, metadata):
    with sqlite3.connect((STAGE / "database.db").as_uri() + "?mode=ro", uri=True) as db:
        names = {row[0] for row in db.execute("SELECT name FROM images")}
        if names != {row["name"] for row in rows}:
            raise ValueError("Database image names do not match the sampled manifest")
        missing = list(db.execute("SELECT i.name FROM images i LEFT JOIN keypoints k USING(image_id) "
                                 "LEFT JOIN descriptors d USING(image_id) WHERE k.image_id IS NULL "
                                 "OR d.image_id IS NULL OR k.rows != d.rows"))
        if missing or list(db.execute("PRAGMA foreign_key_check")):
            raise ValueError(f"Incomplete features or foreign key errors: {missing[:5]}")
        if db.execute("SELECT COUNT(*) FROM matches").fetchone()[0] or db.execute(
                "SELECT COUNT(*) FROM two_view_geometries").fetchone()[0]:
            raise ValueError("This preparation stage must not contain matching results")
        per_source = []
        for meta in metadata:
            subset = [row for row in rows if row["source"] == meta["file"]]
            features = list(db.execute("SELECT k.rows FROM images i JOIN keypoints k USING(image_id) "
                                      "WHERE i.name LIKE ?", (meta["name_prefix"] + "%",)))
            counts = np.array([row[0] for row in features])
            times = np.array([float(row["time"]) for row in subset])
            if not np.all(np.diff(times) > 0):
                raise ValueError("Sample timestamps are not strictly ordered")
            per_source.append(dict(source=meta["file"], source_id=meta["source_id"],
                                   camera_id=meta["camera_id"], sampled=len(subset),
                                   first_time_s=float(times[0]), last_time_s=float(times[-1]),
                                   max_sample_gap_s=float(np.max(np.diff(times))),
                                   feature_count_min=int(counts.min()), feature_count_median=float(np.median(counts)),
                                   feature_count_max=int(counts.max()), features_total=int(counts.sum())))
    return dict(sources=per_source, sampled_total=len(rows), feature_threads=2,
                sift_max_num_features=2800, sift_first_octave=-1, matching_performed=False,
                old_features_recomputed=False, geometry_performed=False,
                camera_policy="Separate provisional SIMPLE_PINHOLE camera for each recording; old K is a seed, not calibrated evidence.",
                training_sources=[meta["file"] for meta in metadata], held_out_sources=[])


def main():
    start = time.monotonic()
    cv2.setNumThreads(1)
    STAGE.mkdir(parents=True, exist_ok=True)
    metadata = [source_metadata(source, index + 2) for index, source in enumerate(SOURCES)]
    metadata_file = STAGE / "metadata.json"
    if metadata_file.exists():
        previous = json.loads(metadata_file.read_text(encoding="utf-8"))
        if previous["sources"] != metadata:
            raise ValueError("Input metadata or hashes changed; refusing to reuse the cache")
    else:
        save_json(metadata_file, dict(sources=metadata, name_audit=check_names(),
                  fov_verified=False,
                  user_report=dict(sources=[source.name for source in SOURCES], device="iPhone 17",
                                   recording_setting="HD 60 fps", lens="default main camera 1x",
                                   lens_switching=False, zoom_changes=False,
                                   evidence="User confirmation; camera intrinsics and stabilization crop have not been measured."),
                  interpretation="Matching dimensions do not establish identical FOV, crop, stabilization, or calibration."))
    rows = sample(metadata)
    contact_sheet(rows)
    print("[new] Sampling ready: " + json.dumps({meta["file"]: sum(row["source"] == meta["file"] for row in rows)
                                                for meta in metadata}), flush=True)
    extract(rows, metadata)
    report = audit(rows, metadata)
    report["elapsed_s"] = time.monotonic() - start
    save_json(STAGE / "preparation_audit.json", report)
    (STAGE / "features.complete").write_text("complete\n", encoding="ascii")
    print(json.dumps(report, ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    main()
