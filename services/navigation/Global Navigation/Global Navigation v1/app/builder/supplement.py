"""Select source-balanced SIFT observations of triangulated landmarks for turn recovery."""
from collections import defaultdict
from contextlib import closing
import csv
import hashlib
from pathlib import Path
import sqlite3

import numpy as np
import pycolmap


MAX_VIEWS = 384
MAX_ROWS_PER_VIEW = 160


def _sample_views(build_dir, model):
    images = {im.name: im for im in model.images.values() if im.has_pose}
    source_file = build_dir / "sources.csv"
    if not source_file.is_file():
        source_file = build_dir / "frames.csv"
    groups = defaultdict(list)
    with source_file.open(encoding="utf-8-sig", newline="") as stream:
        for row in csv.DictReader(stream):
            image = images.get(row["name"])
            if image is not None:
                groups[row.get("source_id") or row.get("source", "")].append((float(row["time"]), image))

    # Thin short time intervals, but keep candidate views when the wearer turns.
    candidates = []
    for shots in groups.values():
        selected = []
        last_time, last_direction = None, None
        for t, image in sorted(shots, key=lambda item: (item[0], item[1].name)):
            direction = image.cam_from_world().rotation.matrix()[2]
            if last_time is not None and t - last_time < .4 and direction @ last_direction > .973:
                continue
            selected.append(image)
            last_time, last_direction = t, direction
        if selected:
            candidates.append(selected)

    # Give short recordings their whole share and distribute unused slots to longer ones.
    quotas = np.zeros(len(candidates), dtype=int)
    counts = np.asarray([len(views) for views in candidates], dtype=int)
    remaining = min(MAX_VIEWS, int(counts.sum()))
    while remaining:
        eligible = np.flatnonzero(quotas < counts)
        take = min(remaining, len(eligible))
        used = eligible[np.linspace(0, len(eligible) - 1, take, dtype=int)]
        quotas[used] += 1
        remaining -= take
    return [views[i] for views, count in zip(candidates, quotas)
            for i in np.linspace(0, len(views) - 1, count, dtype=int)]


def _select_landmarks(image, model, camera, database):
    record = database.execute("SELECT rows,cols,data FROM descriptors WHERE image_id=?",
                              (image.image_id,)).fetchone()
    if record is None or record[1] != 128:
        raise ValueError(f"Missing SIFT measurements for {image.name}")
    features = np.frombuffer(record[2], dtype=np.uint8).reshape(record[0], 128)
    cells = defaultdict(list)
    for idx in image.get_observation_point2D_idxs():
        idx = int(idx)
        feature = image.point2D(idx)
        label = int(feature.point3D_id)
        point = model.point3D(label)
        support = point.track.length()
        if support < 3 or not 0 <= point.error <= 2.8 or not features[idx].any():
            continue
        x, y = feature.xy
        cell = (min(9, max(0, int(10*x/camera.width))), min(5, max(0, int(6*y/camera.height))))
        quality = min(support, 16) / (1 + point.error)
        cells[cell].append((quality, label, idx))
    if len(cells) < 5:
        return []
    # Select in rounds so a textured wall cannot take the whole view's feature budget.
    buckets = [sorted(rows, reverse=True)[:4] for rows in cells.values()]
    chosen, seen = [], set()
    for level in range(4):
        rows = sorted((bucket[level] for bucket in buckets if len(bucket) > level), reverse=True)
        for _, label, idx in rows:
            if label not in seen:
                seen.add(label)
                chosen.append((label, model.point3D(label).xyz.copy(), features[idx].copy()))
                if len(chosen) == MAX_ROWS_PER_VIEW:
                    return chosen
    return chosen if len(chosen) >= 18 else []


def build_supplement(build_dir):
    """Build an optional supplemental bank in an unpublished build, using measured 2D–3D pairs."""
    build_dir = Path(build_dir)
    model = pycolmap.Reconstruction(build_dir / "sparse/0")
    names, ids, xyz, descriptors, ref_ids, camera_ids = [], [], [], [], [], []
    database = (build_dir / "database.db").resolve().as_uri() + "?mode=ro"
    with closing(sqlite3.connect(database, uri=True)) as db:
        for image in _sample_views(build_dir, model):
            camera = model.cameras[image.camera_id]
            rows = _select_landmarks(image, model, camera, db)
            if not rows:
                continue
            ref_id = len(names)
            names.append(image.name)
            camera_ids.append(image.camera_id)
            for label, coord, desc in rows:
                ids.append(label)
                xyz.append(coord)
                descriptors.append(desc)
                ref_ids.append(ref_id)
    if not names:
        return None
    output = build_dir / "supplemental.npz"
    frozen = hashlib.sha256((build_dir / "frozen.json").read_bytes()).hexdigest()
    np.savez_compressed(output, frozen_sha256=np.array(frozen),
                        camera_ids=np.asarray(camera_ids, dtype=np.int32),
                        ref_names=np.asarray(names), ref_ids=np.asarray(ref_ids, dtype=np.int32),
                        landmark_ids=np.asarray(ids, dtype=np.int64), xyz=np.asarray(xyz, dtype=np.float32),
                        desc=np.asarray(descriptors, dtype=np.uint8))
    return output
