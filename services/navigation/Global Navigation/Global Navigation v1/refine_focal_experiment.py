"""Refine one preserved reconstruction's focal length, poses and landmarks."""
import argparse
import csv
import json
from pathlib import Path
import shutil
import sys
import time

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "app"))

import cv2
import pycolmap as pc
from builder.trajectory_quality import trajectory_diagnostics


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--stage", type=Path, default=ROOT / ".cache/route_samples_merged/reconstruction")
    parser.add_argument("--output", type=Path, default=ROOT / ".cache/route_samples_merged/focal-refined")
    parser.add_argument("--max-iterations", type=int, default=40)
    args = parser.parse_args()
    stage, output = args.stage.resolve(), args.output.resolve()
    output.mkdir(parents=True, exist_ok=True)
    if any(output.iterdir()):
        raise FileExistsError("Refinement output already contains preserved evidence")
    with (stage / "frames.csv").open(encoding="utf-8", newline="") as handle:
        records = [(r["name"], int(r["frame"]), float(r["time"]), r["source"], int(r["source_id"]))
                   for r in csv.DictReader(handle)]
    rec = pc.Reconstruction(args.model.resolve())
    before = trajectory_diagnostics(rec, records)
    initial_focal = {camera_id: float(camera.params[0]) for camera_id, camera in rec.cameras.items()}
    report = dict(input_model=str(args.model.resolve()), initial_focal_px=initial_focal,
                  initial_reprojection_px=rec.compute_mean_reprojection_error(), before=before,
                  interpretation="A 25 percent change from the heuristic initial focal is a diagnostic flag, not a physical calibration bound; trajectory and graph checks remain required")
    (output / "before.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    cv2.setNumThreads(1)
    opts = pc.BundleAdjustmentOptions()
    opts.refine_focal_length = True
    opts.refine_principal_point = opts.refine_extra_params = False
    opts.ceres.use_gpu = False
    opts.ceres.solver_options.num_threads = 6
    opts.ceres.solver_options.max_num_iterations = args.max_iterations
    opts.print_summary = True
    print(f"[focal] Joint BA, starting focal {initial_focal}, max {args.max_iterations} iterations", flush=True)
    pc.bundle_adjustment(rec, opts)
    saved = output / "bundle-adjusted"
    saved.mkdir()
    rec.write(saved)
    final_focal = {camera_id: float(camera.params[0]) for camera_id, camera in rec.cameras.items()}
    print(f"[focal] Refined focal {final_focal}; retriangulating with these poses", flush=True)
    shutil.copy2(stage / "database.db", output / "database.db")
    shutil.copy2(stage / "frames.csv", output / "frames.csv")
    with pc.Database.open(output / "database.db") as db:
        for camera in rec.cameras.values():
            db.update_camera(camera)
    model = output / "sparse/0"
    model.mkdir(parents=True)
    refine = pc.IncrementalPipelineOptions()
    refine.num_threads = 6
    refine.ba_use_gpu = False
    refine.ba_global_max_num_iterations = 30
    refine.ba_global_max_refinements = 2
    rec = pc.triangulate_points(rec, output / "database.db", stage / "images", model,
                                options=refine, refine_intrinsics=False)
    quality = trajectory_diagnostics(rec, records)
    report.update(final_focal_px=final_focal,
                  focal_changed_more_than_25_percent=any(not .75 <= final_focal[k]/v <= 1.25 for k,v in initial_focal.items()),
                  focal_within_broad_camera_bounds=all(.25 < camera.params[0]/max(camera.width,camera.height) < 4.
                                                       for camera in rec.cameras.values()),
                  registered=rec.num_reg_images(), landmarks=rec.num_points3D(),
                  final_reprojection_px=rec.compute_mean_reprojection_error(), after=quality)
    (output / "trajectory_quality.json").write_text(json.dumps(quality, indent=2), encoding="utf-8")
    (output / "refinement_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps({k:v for k,v in report.items() if k not in ("before", "after")}, indent=2), flush=True)
    print(f"[focal] Trajectory severe jumps: {quality['severe_jump_start_times_s']}", flush=True)


if __name__ == "__main__":
    started = time.monotonic()
    try:
        main()
    finally:
        print(f"[focal] Elapsed {time.monotonic()-started:.1f}s; original model preserved", flush=True)
