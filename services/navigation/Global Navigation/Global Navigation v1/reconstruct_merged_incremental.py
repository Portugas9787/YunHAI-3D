"""One incremental comparison using the newly merged two-recording database."""
import csv
import json
from pathlib import Path
import sys
import time

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "app"))

import cv2
import numpy as np
import pycolmap as pc
from builder.trajectory_quality import trajectory_diagnostics

STAGE = ROOT / ".cache/route_samples_merged/reconstruction"
OUTPUT = ROOT / ".cache/route_samples_merged/incremental"


def main():
    OUTPUT.mkdir(parents=True, exist_ok=True)
    if any(OUTPUT.iterdir()):
        raise FileExistsError("Incremental output already contains retained experiment evidence")
    cv2.setNumThreads(1)
    pc.logging.minloglevel = int(pc.logging.WARNING)
    opts = pc.IncrementalPipelineOptions()
    opts.num_threads = opts.mapper.num_threads = 6
    opts.random_seed = opts.mapper.random_seed = 13
    opts.ba_use_gpu = False
    opts.ba_refine_focal_length = opts.ba_refine_extra_params = False
    opts.mapper.abs_pose_refine_focal_length = opts.mapper.abs_pose_refine_extra_params = False
    opts.mapper.abs_pose_max_error = 6.
    opts.mapper.init_min_tri_angle = 8.
    opts.ba_global_max_num_iterations = 40
    opts.ba_local_max_num_iterations = 25
    opts.ba_global_max_refinements = 2
    opts.ba_global_frames_ratio = opts.ba_global_points_ratio = 1.4
    opts.ba_global_frames_freq = 100
    opts.ba_global_points_freq = 30000
    opts.max_num_models = 6
    events = 0

    def progress():
        nonlocal events
        events += 1
        if events % 50 == 0:
            print(f"[merged incremental] Registration events: {events}", flush=True)

    print("[merged incremental] Starting with saved cross-recording matches and six CPU threads", flush=True)
    models = pc.incremental_mapping(STAGE / "database.db", STAGE / "images", OUTPUT,
                                    options=opts, next_image_callback=progress)
    with (STAGE / "frames.csv").open(encoding="utf-8", newline="") as handle:
        records = [(r["name"], int(r["frame"]), float(r["time"]), r["source"], int(r["source_id"]))
                   for r in csv.DictReader(handle)]
    reports = []
    for model_id, model in models.items():
        names = {im.name for im in model.images.values() if im.has_pose}
        sources = []
        for source_id in (0, 1):
            t = [r[2] for r in records if r[4] == source_id and r[0] in names]
            sources.append(dict(source_id=source_id, registered=len(t),
                                first_s=min(t) if t else None, last_s=max(t) if t else None,
                                maximum_gap_s=float(np.diff(t).max()) if len(t)>1 else None))
        report = dict(model_id=model_id, registered=model.num_reg_images(), landmarks=model.num_points3D(),
                      mean_reprojection_px=model.compute_mean_reprojection_error(), sources=sources)
        try:
            quality = trajectory_diagnostics(model, records)
            (OUTPUT / str(model_id) / "trajectory_quality.json").write_text(
                json.dumps(quality, indent=2), encoding="utf-8")
            report["trajectory"] = quality
        except ValueError as error:
            report["trajectory_error"] = str(error)
        reports.append(report)
    (OUTPUT / "quality.json").write_text(json.dumps(reports, indent=2), encoding="utf-8")
    print(json.dumps(reports, indent=2), flush=True)


if __name__ == "__main__":
    started = time.monotonic()
    try:
        main()
    finally:
        print(f"[merged incremental] Elapsed {time.monotonic()-started:.1f}s; evidence preserved", flush=True)
