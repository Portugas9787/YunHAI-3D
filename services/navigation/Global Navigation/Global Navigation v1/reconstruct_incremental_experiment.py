"""Compare incremental geometry to the saved global-mapper experiment."""
import csv
import json
from pathlib import Path
import time

import cv2
import numpy as np
import pycolmap as pc

ROOT = Path(__file__).resolve().parent
STAGE = ROOT / ".cache/route_sample1/reconstruction"
OUTPUT = ROOT / ".cache/route_sample1/incremental"


def main():
    OUTPUT.mkdir(parents=True, exist_ok=True)
    cv2.setNumThreads(1)
    pc.logging.minloglevel = int(pc.logging.WARNING)
    opts = pc.IncrementalPipelineOptions()
    opts.num_threads = opts.mapper.num_threads = 6
    opts.random_seed = opts.mapper.random_seed = 13
    opts.ba_use_gpu = False
    opts.ba_refine_focal_length = False
    opts.ba_refine_extra_params = False
    opts.mapper.abs_pose_refine_focal_length = False
    opts.mapper.abs_pose_refine_extra_params = False
    opts.mapper.abs_pose_max_error = 6.
    opts.mapper.init_min_tri_angle = 8.
    opts.ba_global_max_num_iterations = 40
    opts.ba_local_max_num_iterations = 25
    opts.ba_global_max_refinements = 2
    opts.ba_global_frames_ratio = 1.4
    opts.ba_global_points_ratio = 1.4
    opts.ba_global_frames_freq = 100
    opts.ba_global_points_freq = 30000
    print("Incremental reconstruction: six CPU threads, saved verified image pairs", flush=True)
    models = pc.incremental_mapping(STAGE / "database.db", STAGE / "images", OUTPUT, options=opts)
    with (STAGE / "frames.csv").open(encoding="utf-8", newline="") as handle:
        times = {r["name"]: float(r["time"]) for r in csv.DictReader(handle)}
    quality = []
    for model_id, model in models.items():
        images = sorted((im for im in model.images.values() if im.has_pose), key=lambda im: times[im.name])
        t = np.array([times[im.name] for im in images])
        p = np.stack([im.projection_center() for im in images])
        steps = np.linalg.norm(np.diff(p, axis=0), axis=1)
        worst = np.argsort(-steps)[:8]
        item = dict(model_id=model_id, registered=len(images), landmarks=model.num_points3D(),
                    first_s=float(t[0]), last_s=float(t[-1]), max_gap_s=float(np.diff(t).max()),
                    reprojection_px=model.compute_mean_reprojection_error(),
                    step_p50_p95_p99=np.percentile(steps, [50, 95, 99]).tolist(),
                    worst_steps=[dict(a=images[i].name, b=images[i+1].name, time_a=float(t[i]),
                                      time_b=float(t[i+1]), distance=float(steps[i])) for i in worst])
        quality.append(item)
    (OUTPUT / "quality.json").write_text(json.dumps(quality, indent=2), encoding="utf-8")
    print(json.dumps(quality, indent=2), flush=True)


if __name__ == "__main__":
    start = time.monotonic()
    try:
        main()
    finally:
        print(f"Elapsed {time.monotonic()-start:.1f}s", flush=True)
