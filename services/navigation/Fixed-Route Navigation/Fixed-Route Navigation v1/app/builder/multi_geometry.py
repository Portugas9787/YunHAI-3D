"""Reconstruct overlapping, single-lens RGB recordings in a common coordinate frame."""
import csv
import hashlib
import itertools
import math
import os
import sqlite3
import time
from collections import Counter, defaultdict
from pathlib import Path

import av
import cv2
import numpy as np
import pycolmap as pc

from .reference_geometry import _report_geometry, focal_prior, level_diagnostics, save_json
from tracker.online import calibration_rotation


def _collect_frames(sources, output, observer=None):
    images = output / "images"
    images.mkdir()
    records = []
    target = None
    last_preview = 0.
    cv2.setNumThreads(1)
    with (output / "frames.csv").open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(("name", "frame", "time", "source", "source_id"))
        for source_id, source in enumerate(sources):
            print(f"[map] Sampling {source_id+1}/{len(sources)}: {source.name}", flush=True)
            start_count = len(records)
            with av.open(str(source)) as clip:
                if not clip.streams.video:
                    raise ValueError(f"No video stream: {source}")
                stream = clip.streams.video[0]
                stream.codec_context.thread_count = 2
                last_probe = last_saved = -math.inf
                prev_small = last_frame = None

                def save(frame, idx, seconds):
                    nonlocal last_saved, prev_small, last_preview
                    scaled = frame.to_ndarray(width=target[1 if turns%2 else 0],
                                              height=target[0 if turns%2 else 1], format="bgr24")
                    if turns:
                        scaled = np.ascontiguousarray(np.rot90(scaled, turns))
                    name = f"s{source_id:03d}_{idx:08d}.jpg"
                    ok, jpg = cv2.imencode(".jpg", scaled, [cv2.IMWRITE_JPEG_QUALITY, 94])
                    if not ok:
                        raise IOError(f"Cannot encode {source.name} frame {idx}")
                    jpg.tofile(images / name)
                    row = (name, idx, seconds, source.name, source_id)
                    records.append(row)
                    writer.writerow(row)
                    last_saved = seconds
                    prev_small = cv2.resize(cv2.cvtColor(scaled, cv2.COLOR_BGR2GRAY), (96, 54))
                    if observer and time.monotonic()-last_preview >= .6:
                        observer("frames", frame=idx, seconds=seconds, keyframes=len(records),
                                 image=images / name, source=source.name)
                        last_preview = time.monotonic()

                for idx, frame in enumerate(clip.decode(stream)):
                    if frame.pts is None:
                        raise ValueError(f"No frame timestamp: {source.name}, frame {idx}")
                    if idx == 0:
                        first_pts = frame.pts
                        if target is None:
                            turns = round(frame.rotation/90)
                            w, h = ((frame.height, frame.width) if turns%2 else (frame.width, frame.height))
                            s = min(1., 960/max(w, h))
                            target = (max(1, round(w*s)), max(1, round(h*s)))
                        turns = calibration_rotation(frame, *target)
                        original_shape = (frame.width, frame.height, frame.rotation)
                    if (frame.width, frame.height, frame.rotation) != original_shape:
                        raise ValueError(f"Changing resolution/rotation inside {source.name} is unsupported")
                    seconds = float((frame.pts-first_pts)*stream.time_base)
                    last_frame = (frame, idx, seconds)
                    if seconds-last_probe < .20:
                        continue
                    last_probe = seconds
                    if prev_small is not None and seconds-last_saved < .55:
                        small = frame.to_ndarray(width=54 if turns%2 else 96,
                                                 height=96 if turns%2 else 54, format="gray")
                        small = np.ascontiguousarray(np.rot90(small, turns))
                        if cv2.norm(small, prev_small, cv2.NORM_L1)/small.size < 29.:
                            continue
                    save(frame, idx, seconds)
                if last_frame and last_frame[2] != last_saved:
                    save(*last_frame)
            if len(records)-start_count < 3:
                raise ValueError(f"Too few distinct frames for SfM: {source.name}")
            handle.flush()
    return records


def _extract(output):
    opts = pc.FeatureExtractionOptions()
    opts.num_threads = min(6, os.cpu_count() or 1)
    opts.sift.first_octave = -1
    opts.sift.max_num_features = 1600
    reader = pc.ImageReaderOptions()
    reader.camera_model = "SIMPLE_PINHOLE"
    reader.default_focal_length_factor = .9
    pc.logging.minloglevel = int(pc.logging.WARNING)
    pc.extract_features(output / "database.db", output / "images", camera_mode=pc.CameraMode.SINGLE,
                        reader_options=reader, extraction_options=opts, device=pc.Device.cpu)


def _unit(vector):
    return vector.ravel()/max(np.linalg.norm(vector), 1e-8)


def _make_pairs(records, output):
    """Generate candidates only; COLMAP SIFT matching and epipolar RANSAC verify them."""
    groups = np.random.default_rng(51).permutation(256)[:40].reshape(4, 10)
    bitweights = (1 << np.arange(10)).astype(np.int32)
    orb = cv2.ORB_create(nfeatures=500, fastThreshold=10)
    bags, appearances = [], []
    per_source = defaultdict(list)
    for i, (name, _, _, _, source_id) in enumerate(records):
        per_source[source_id].append(i)
        image = cv2.imdecode(np.fromfile(output/"images"/name, np.uint8), cv2.IMREAD_REDUCED_GRAYSCALE_2)
        _, desc = orb.detectAndCompute(image, None)
        if desc is None:
            desc = np.empty((0, 32), np.uint8)
        bits = np.unpackbits(desc, axis=1)
        bag = [np.bincount(bits[:, g] @ bitweights, minlength=1024) for g in groups]
        bags.append(np.concatenate(bag).astype("f"))
        gray = cv2.resize(image, (32, 18), interpolation=cv2.INTER_AREA).astype("f")
        detail = gray - cv2.GaussianBlur(gray, (5, 5), 1)
        appearances.append(_unit(np.r_[.7*_unit(gray-gray.mean()), _unit(detail)]))
    bag = np.stack(bags)
    del bags
    bag *= np.log((len(bag)+1)/(1+(bag>0).sum(0))).astype("f")
    np.sqrt(bag, out=bag)
    bag /= np.maximum(np.linalg.norm(bag, axis=1, keepdims=True), 1e-8)
    appearances = np.stack(appearances)
    pairs = set()

    def add(i, j):
        if i != j:
            pairs.add((min(i, j), max(i, j)))

    for ids in per_source.values():
        for k, i in enumerate(ids):
            for step in (1, 2, 4, 8):
                if k+step < len(ids):
                    add(i, ids[k+step])

    # Every second view probes other recordings and distant same-video loop closures.
    # Low-rate independent probes into each clip preserve connections to shorter clips.
    queries = [i for ids in per_source.values() for i in ids[::2]]
    times = np.asarray([r[2] for r in records])
    source_ids = np.asarray([r[4] for r in records])
    for start in range(0, len(queries), 64):
        batch = queries[start:start+64]
        appearance = appearances[batch] @ appearances.T
        local = bag[batch] @ bag.T
        for array in (appearance, local):
            array -= np.median(array, axis=1, keepdims=True)
            array /= np.maximum(np.percentile(array, 90, axis=1, keepdims=True), .02)
        score = np.maximum(.7*local+.3*appearance, .22*local+.78*appearance)
        for j, i in enumerate(batch):
            row = score[j]
            row[(source_ids==source_ids[i]) & (np.abs(times-times[i])<9)] = -np.inf
            selected = defaultdict(list)
            for other in np.argsort(-row):
                if not np.isfinite(row[other]):
                    break
                seen = selected[source_ids[other]]
                if len(seen)>=2 or any(abs(times[other]-t)<1.2 for t in seen):
                    continue
                add(i, int(other))
                seen.append(times[other])
                if sum(map(len, selected.values())) >= 5:
                    break
            if (start+j)%5 == 0:
                for src, ids in per_source.items():
                    if src != source_ids[i]:
                        rank = np.argmax(row[ids])
                        add(i, ids[rank])
    pairfile = output / "candidate_pairs.txt"
    with pairfile.open("w", encoding="utf-8", newline="\n") as handle:
        for a, b in sorted(pairs):
            handle.write(f"{records[a][0]} {records[b][0]}\n")
    print(f"[map] Matching {len(pairs):,} candidate pairs", flush=True)
    return pairfile


def _match(output, pairfile):
    opts = pc.FeatureMatchingOptions()
    opts.num_threads = min(6, os.cpu_count() or 1)
    opts.use_gpu = False
    pairs = pc.ImportedPairingOptions()
    pairs.match_list_path = pairfile
    pairs.block_size = 128
    verify = pc.TwoViewGeometryOptions()
    verify.ransac.max_error = 3.
    verify.ransac.max_num_trials = 1800
    verify.ransac.random_seed = 13
    pc.logging.minloglevel = int(pc.logging.WARNING)
    pc.match_image_pairs(output/"database.db", opts, pairs, verify, device=pc.Device.cpu)


def _solve(output, observer=None):
    database = output / "database.db"
    focal, informative = focal_prior(database)
    # PyCOLMAP counts attempted pairs with zero inliers in num_verified_image_pairs().
    with sqlite3.connect(database) as sql:
        pairs = sql.execute("SELECT COUNT(*) FROM two_view_geometries WHERE rows >= 15").fetchone()[0]
    with pc.Database.open(database) as db:
        if pairs < 3:
            raise ValueError("Too few geometrically verified views. Film overlapping views of static objects.")
        cameras = db.read_all_cameras()
        if len(cameras) != 1:
            raise ValueError("This tracker expects a shared pinhole camera across the recordings.")
        camera = cameras[0]
        camera.params = [focal, camera.width/2, camera.height/2]
        camera.has_prior_focal_length = bool(informative)
        db.update_camera(camera)
    if observer:
        observer("solve", pairs=pairs)
    print(f"[map] Solving {pairs:,} verified image pairs, focal estimate {focal:.1f} px", flush=True)
    opts = pc.GlobalPipelineOptions()
    threads = min(6, os.cpu_count() or 1)
    opts.num_threads = opts.mapper.num_threads = threads
    opts.random_seed = opts.mapper.random_seed = opts.mapper.global_positioning.random_seed = 13
    opts.mapper.global_positioning.use_gpu = False
    opts.mapper.bundle_adjustment.ceres.use_gpu = False
    opts.mapper.bundle_adjustment.ceres.solver_options.num_threads = threads
    opts.mapper.bundle_adjustment.ceres.solver_options.max_num_iterations = 50
    opts.mapper.bundle_adjustment.refine_focal_length = not informative
    opts.mapper.bundle_adjustment.refine_extra_params = False
    opts.mapper.keep_max_num_tracks = 65000
    opts.mapper.track_required_tracks_per_view = 180
    opts.mapper.ba_num_iterations = 3
    opts.mapper.skip_retriangulation = True
    scratch = output / "global"
    scratch.mkdir()
    models = pc.global_mapping(database, output/"images", scratch, opts)
    if not models:
        raise ValueError("No connected model. Record shared, textured views with some walking translation.")
    winner = max(models.values(), key=lambda rec: rec.num_reg_images())
    del models
    camera = next(iter(winner.cameras.values()))
    if (not np.isfinite(camera.params).all()
            or not .25 < camera.params[0]/max(camera.width, camera.height) < 4.):
        raise ValueError("The recovered focal length is implausible for a shared RGB pinhole camera.")
    with pc.Database.open(database) as db:
        db.update_camera(camera)
    print(f"[map] Retriangulating landmarks for {winner.num_reg_images():,} registered cameras", flush=True)
    if observer:
        observer("triangulate", registered=winner.num_reg_images(), landmarks=winner.num_points3D())
    refine = pc.IncrementalPipelineOptions()
    refine.num_threads = threads
    refine.ba_use_gpu = False
    refine.ba_global_max_num_iterations = 30
    refine.ba_global_max_refinements = 2
    model = output/"sparse/0"
    model.mkdir(parents=True)
    result = pc.triangulate_points(winner, database, output/"images", model,
                                   options=refine, refine_intrinsics=False)
    return result, informative, pairs


def _check_connections(rec, records, sources):
    """A component must share triangulated landmarks, across multiple views on both sides."""
    by_name = {r[0]: r for r in records}
    by_id = {im.image_id: by_name[im.name][4] for im in rec.images.values() if im.has_pose}
    counts = Counter(by_id.values())
    for n, source in enumerate(sources):
        if counts[n] < 3:
            raise ValueError(f"Only {counts[n]} frames from {source.name} were registered to the shared map.")
    bridges, view_sets = Counter(), {}
    for point in rec.points3D.values():
        if point.track.length()<3 or not 0 <= point.error <= 3.:
            continue
        views = defaultdict(list)
        for observation in point.track.elements:
            source_id = by_id[observation.image_id]
            views[source_id].append(observation.image_id)
        for a, b in itertools.combinations(sorted(views), 2):
            pair = (a, b)
            bridges[pair] += 1
            if pair not in view_sets:
                view_sets[pair] = (set(), set())
            view_sets[pair][0].update(views[a])
            view_sets[pair][1].update(views[b])
    neighbors = defaultdict(set)
    evidence = []
    for (a,b), shared in sorted(bridges.items()):
        left, right = map(len, view_sets[(a,b)])
        supported = shared>=18 and min(left, right)>=2
        if supported:
            neighbors[a].add(b)
            neighbors[b].add(a)
        evidence.append(dict(a=sources[a].name, b=sources[b].name, shared_landmarks=shared,
                             views_a=left, views_b=right, accepted=supported))
    reached, stack = {0}, [0]
    while stack:
        for neighbor in neighbors[stack.pop()]-reached:
            reached.add(neighbor)
            stack.append(neighbor)
    if len(reached)!=len(sources):
        disconnected = ", ".join(s.name for i,s in enumerate(sources) if i not in reached)
        raise ValueError(f"No supported 3D link to the primary route for: {disconnected}. "
                         "Film overlapping fixed objects from different nearby positions.")
    return counts, evidence


def _source_hashes(sources):
    digests = []
    seen = {}
    for source in sources:
        with source.open("rb") as handle:
            digest = hashlib.file_digest(handle, "sha256").hexdigest()
        if digest in seen:
            raise ValueError(f"{source.name} and {seen[digest]} are byte-identical recordings. "
                             "Supply each recording once.")
        seen[digest] = source.name
        digests.append(digest)
    return digests


def _finish(rec, sources, records, output, informative, pairs, observer=None, hashes=None):
    model = output / "sparse/0"
    error = rec.compute_mean_reprojection_error()
    if rec.num_points3D()<18 or not np.isfinite(error) or not rec.is_valid():
        raise ValueError("The reconstruction has insufficient valid triangulated landmarks.")
    counts, evidence = _check_connections(rec, records, sources)
    by_name = {im.name: im for im in rec.images.values() if im.has_pose}
    primary = [r[:3] for r in records if r[4]==0]
    times = [r[2] for r in primary if r[0] in by_name]
    end = primary[-1][2]
    gap = float(max(np.diff([0., *times, end])))
    if (max(times[0], end-times[-1])>2. or gap>max(2.5, min(8., .065*end))):
        raise ValueError(f"Missing connected poses along the primary route. First and last covered at "
                         f"{times[0]:.2f}/{times[-1]:.2f} s of {end:.2f} s, largest gap {gap:.2f} s.")
    vertical = level_diagnostics(rec, output/"images")
    if vertical:
        save_json(model/"vertical.json", vertical)
    with (model/"reference_poses.csv").open("w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(("name", "t", "x", "y", "z", "fx", "fy", "fz", "ux", "uy", "uz",
                         "n3d", "source", "source_id"))
        for name, _, t, source, source_id in records:
            if name in by_name:
                image = by_name[name]
                rotation = image.cam_from_world().rotation.matrix()
                writer.writerow((name, t, *image.projection_center(), *rotation[2], *-rotation[1],
                                 image.num_points3D, source, source_id))
    if observer:
        _report_geometry(observer, "geometry", rec, primary, by_name,
                         vertical["world_up"] if vertical else None)
    sampled = Counter(r[4] for r in records)
    hashes = hashes if hashes is not None else _source_hashes(sources)
    training = []
    for i, source in enumerate(sources):
        entries = [r for r in records if r[4] == i]
        covered = [r[2] for r in entries if r[0] in by_name]
        duration = entries[-1][2]
        max_gap = float(max(np.diff([0., *covered, duration])))
        training.append(dict(file=source.name, source_id=i, sha256=hashes[i],
                             sampled=sampled[i], registered=counts[i], duration_s=duration,
                             first_registered_s=covered[0], last_registered_s=covered[-1],
                             maximum_gap_s=max_gap))
        print(f"[map] {source.name}: {counts[i]}/{sampled[i]} registered, "
              f"largest interval without another pose {max_gap:.2f} s", flush=True)
    camera = next(iter(rec.cameras.values()))
    info = dict(reference_file=sources[0].name, route_video=sources[0].name, sha256=training[0]["sha256"],
                training_sources=training, keyframes=len(records), registered=rec.num_reg_images(),
                landmarks=rec.num_points3D(), observations=rec.compute_num_observations(),
                mean_reprojection_px=error, camera_model=camera.model_name, intrinsics=camera.params.tolist(),
                units="monocular arbitrary", calibration_informative_pairs=informative,
                maximum_reference_gap_s=gap, duration_s=end, scene_vertical=vertical,
                verified_pairs=pairs, cross_recording_landmarks=evidence)
    with sqlite3.connect(output/"database.db") as db:
        checkpoint = db.execute("PRAGMA wal_checkpoint(TRUNCATE)").fetchone()
        if checkpoint[0]:
            raise IOError("Could not checkpoint the SfM database before publication")
    save_json(output/"frozen.json", info)
    print(f"[map] Registered {info['registered']}/{len(records)} frames from {len(sources)} videos; "
          f"{info['landmarks']:,} landmarks", flush=True)
    return info


def build_multi_reference(sources, output, observer=None):
    """Build from raw recordings with a common lens/FOV. The first recording defines the route."""
    sources = [Path(s).resolve() for s in sources]
    if len(sources)<2 or len({p.name.casefold() for p in sources})!=len(sources):
        raise ValueError("Supply two or more recordings with unique filenames.")
    for source in sources:
        if not source.is_file():
            raise FileNotFoundError(source)
    output = Path(output).resolve()
    output.mkdir(parents=True, exist_ok=True)
    if any(output.iterdir()):
        raise FileExistsError(f"A new or empty raw geometry directory is required: {output}")
    hashes = _source_hashes(sources)
    records = _collect_frames(sources, output, observer)
    if observer:
        observer("features", keyframes=len(records))
    print(f"[map] Extracting CPU SIFT features from {len(records):,} images", flush=True)
    _extract(output)
    if observer:
        observer("matching", keyframes=len(records), feature_db=str(output/"database.db"))
    pairfile = _make_pairs(records, output)
    _match(output, pairfile)
    rec, informative, pairs = _solve(output, observer)
    return _finish(rec, sources, records, output, informative, pairs, observer, hashes)
