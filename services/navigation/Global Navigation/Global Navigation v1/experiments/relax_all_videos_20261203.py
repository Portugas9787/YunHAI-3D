"""Run one bounded free-pose BA candidate from a completed 17-source model.

Only the coordinate gauge is fixed. The default keeps the shared focal length
fixed; --refine-focal permits its optimization. This script never changes the
input model/database, smooths trajectories, removes samples, or publishes maps.
The seconds limit is a Ceres solver budget, not a hard process/IO deadline.
"""
import argparse
from collections import Counter
import json
import math
from pathlib import Path
import shutil
import sys
import time

import pycolmap as pc

ROOT = Path(__file__).resolve().parents[1]
STAGE = ROOT / '.cache/all_videos_20261203/reconstruction'
CANDIDATES = ROOT / '.cache/all_videos_20261203/candidates'
sys.path.insert(0, str(ROOT/'experiments'))
sys.path.insert(0, str(ROOT/'app'))
from build_all_videos_20261203 import SOURCE_ORDER, digest, read_rows, save_json
from builder.trajectory_quality import trajectory_diagnostics


def load_completed_input(candidate, manifest_dir=STAGE):
    """Refuse incomplete, mismatched, or empty inputs before making any output."""
    candidate, manifest_dir = Path(candidate).resolve(), Path(manifest_dir).resolve()
    report_path = candidate/'solve.json'
    if not report_path.is_file():
        raise ValueError(f'Input has no completed solve.json: {candidate}')
    report = json.loads(report_path.read_text(encoding='utf-8'))
    manifest_path, frames_path = manifest_dir/'inputs.json', manifest_dir/'frames.csv'
    manifest = json.loads(manifest_path.read_text(encoding='utf-8'))
    if not report.get('manifest_hash') or report['manifest_hash'] != manifest.get('manifest_hash'):
        raise ValueError('Input solve and complete source manifest do not match')
    records = read_rows(frames_path)
    if {r['source'] for r in records} != set(SOURCE_ORDER):
        raise ValueError('Frame manifest must retain all 17 source recordings')
    if len({r['name'] for r in records}) != len(records):
        raise ValueError('Frame manifest has duplicate image names')
    reported_counts = {r['file']: r['sampled'] for r in report.get('training_sources', [])}
    if reported_counts != dict(Counter(r['source'] for r in records)):
        raise ValueError('Input solve sampled counts do not match the full frame manifest')
    model = candidate/'sparse/0'
    required = [model/name for name in ('cameras.bin','images.bin','points3D.bin')]
    if not all(p.is_file() for p in required):
        raise ValueError('Completed input model artifacts are missing')
    watched = [report_path, manifest_path, frames_path] + sorted(model.glob('*.bin'))
    if (model/'vertical.json').is_file():
        watched.append(model/'vertical.json')
    hashes = {str(p): digest(p) for p in watched}
    rec = pc.Reconstruction(model)
    if rec.num_reg_images() < 3 or rec.num_points3D() == 0:
        raise ValueError('Input model is empty or has fewer than three registered views')
    if rec.num_cameras() != 1:
        raise ValueError('This bounded candidate expects the anchored shared-camera baseline')
    if report.get('registered') != rec.num_reg_images():
        raise ValueError('Input registration count disagrees with its completion report')
    known = {r['name'] for r in records}
    if any(im.has_pose and im.name not in known for im in rec.images.values()):
        raise ValueError('Input model contains registered images outside the source manifest')
    return rec, records, report, hashes


def options_for(*, refine_focal, seconds, iterations):
    if not math.isfinite(seconds) or seconds <= 0 or iterations < 1:
        raise ValueError('seconds and iterations must be positive')
    opts = pc.BundleAdjustmentOptions()
    opts.refine_focal_length = bool(refine_focal)
    opts.refine_principal_point = False
    opts.refine_extra_params = False
    opts.refine_sensor_from_rig = False
    opts.refine_rig_from_world = True
    opts.refine_points3D = True
    opts.ceres.use_gpu = False
    opts.ceres.loss_function_type = pc.LossFunctionType.HUBER
    opts.ceres.loss_function_scale = 1.
    opts.ceres.solver_options.num_threads = 6
    opts.ceres.solver_options.max_num_iterations = int(iterations)
    opts.ceres.solver_options.max_solver_time_in_seconds = float(seconds)
    return opts


def run(candidate, output, *, refine_focal=False, seconds=300., iterations=35):
    candidate, output = Path(candidate).resolve(), Path(output).resolve()
    if output.is_relative_to(candidate) or candidate.is_relative_to(output):
        raise ValueError('Output must be independent of the input candidate directory')
    opts = options_for(refine_focal=refine_focal, seconds=seconds, iterations=iterations)
    rec, records, source_report, source_hashes = load_completed_input(candidate)
    if output.exists() and any(output.iterdir()):
        raise ValueError(f'Refusing to overwrite existing candidate output: {output}')
    output.mkdir(parents=True, exist_ok=True)
    provenance = dict(source_candidate=str(candidate), source_manifest=str(STAGE/'inputs.json'),
                      source_solve=source_report, source_file_sha256=source_hashes,
                      manifest_hash=source_report['manifest_hash'],
                      policy='All registered poses and points variable; coordinate gauge only; no explicit fixed old frames',
                      refine_focal_length=bool(refine_focal), shared_calibration_verified=False,
                      solver_time_budget_s=seconds, max_iterations=iterations, threads=6,
                      loss='HUBER', loss_scale_px=1., runtime_published=False)
    save_json(output/'provenance.json', provenance)
    shutil.copy2(STAGE/'frames.csv', output/'frames.csv')
    shutil.copy2(STAGE/'sources.csv', output/'sources.csv')
    before_images = {i: (im.name, bool(im.has_pose)) for i,im in rec.images.items()}
    before_points = rec.num_points3D()
    before_error = rec.compute_mean_reprojection_error()
    before_camera = next(iter(rec.cameras.values())).params.tolist()
    config = pc.BundleAdjustmentConfig()
    for ident in rec.reg_image_ids():
        config.add_image(ident)
    config.fix_gauge(pc.BundleAdjustmentGauge.TWO_CAMS_FROM_WORLD)
    print(f'[relax] {rec.num_reg_images()} registered views; free poses; refine focal={refine_focal}', flush=True)
    started = time.monotonic()
    summary = pc.create_default_bundle_adjuster(opts, config, rec).solve()
    elapsed = time.monotonic()-started
    if {i: (im.name, bool(im.has_pose)) for i,im in rec.images.items()} != before_images:
        raise ValueError('Bundle adjustment unexpectedly changed image membership or registration state')
    if rec.num_points3D() != before_points:
        raise ValueError('Bundle adjustment unexpectedly removed or added map points')
    # Check source files again: never label a half-replaced input as completed.
    if any(digest(Path(path)) != sha for path,sha in source_hashes.items()):
        raise ValueError('An input artifact changed during relaxation; completion withheld')
    rec.update_point_3d_errors()
    final = output/'sparse/0'
    final.mkdir(parents=True)
    rec.write(final)
    if (candidate/'sparse/0/vertical.json').is_file():
        shutil.copy2(candidate/'sparse/0/vertical.json', final/'vertical.json')
    training, per_source = [], {}
    for source in SOURCE_ORDER:
        rows = [r for r in records if r['source'] == source]
        tuples = [(r['name'],int(r['frame']),float(r['time']),source,int(r['source_id'])) for r in rows]
        count = sum((im := rec.find_image_with_name(r['name'])) is not None and im.has_pose for r in rows)
        training.append(dict(file=source, sampled=len(rows), registered=count))
        try:
            per_source[source] = trajectory_diagnostics(rec, tuples)
        except ValueError as error:
            per_source[source] = dict(registered=count, usable_continuity=False, reason=str(error))
    quality = dict(per_source=per_source,
                   usable_continuity=all(q['usable_continuity'] for q in per_source.values()),
                   severe_jump_count=sum(q.get('severe_jump_count',0) for q in per_source.values()),
                   limitation='Continuity screening only; no ground-truth, absolute-scale, held-out, or traversability validation')
    save_json(output/'trajectory_quality.json', quality)
    report = dict(manifest_hash=source_report['manifest_hash'], training_sources=training,
                  excluded_sources=[], held_out_sources=[], registered=rec.num_reg_images(),
                  landmarks=rec.num_points3D(), mean_reprojection_px=rec.compute_mean_reprojection_error(),
                  input_mean_reprojection_px=before_error, input_intrinsics=before_camera,
                  intrinsics=next(iter(rec.cameras.values())).params.tolist(),
                  refine_focal_length=bool(refine_focal), solver_elapsed_s=elapsed,
                  solver=dict(is_solution_usable=summary.is_solution_usable(),
                              termination_type=str(summary.termination_type),
                              num_residuals=summary.num_residuals,
                              brief_report=summary.brief_report(), summary_text=summary.summary()),
                  trajectory=quality, source_candidate=str(candidate),
                  source_file_sha256=source_hashes, provenance_file=str(output/'provenance.json'),
                  candidate_directory=str(final), runtime_published=False,
                  calibration_policy='Shared pinhole camera; calibration not independently verified',
                  interpretation='Independent diagnostic candidate; no smoothing, sample removal, or publication')
    save_json(output/'solve.json', report)
    print(json.dumps(report, ensure_ascii=False, indent=2), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--input', type=Path, default=CANDIDATES/'anchored')
    parser.add_argument('--output', type=Path)
    parser.add_argument('--refine-focal', action='store_true')
    parser.add_argument('--seconds', type=float, default=300.)
    parser.add_argument('--iterations', type=int, default=35)
    args = parser.parse_args()
    output = args.output or CANDIDATES/('free_pose_refined_focal' if args.refine_focal else 'free_pose_fixed_k')
    run(args.input, output, refine_focal=args.refine_focal, seconds=args.seconds, iterations=args.iterations)


if __name__ == '__main__':
    main()
