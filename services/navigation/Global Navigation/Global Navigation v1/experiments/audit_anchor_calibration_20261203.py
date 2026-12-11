"""Compare fixed/fitted query focal lengths using stable old-map landmarks.

Diagnostic only: an in-map consistency test is not physical camera calibration.
Reads a completed feature/matching database and never changes camera parameters.
"""
import argparse
from collections import Counter, defaultdict
import csv
import json
from pathlib import Path
import sqlite3
import sys

import numpy as np
import pycolmap as pc

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'app'))
from builder.reference_geometry import save_json

PAIR_BASE = 2147483647


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--stage', type=Path, default=ROOT / '.cache/all_videos_20261203/reconstruction')
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--interval', type=float, default=5.)
    args = parser.parse_args()
    args.stage = args.stage.resolve()
    pc.logging.minloglevel = int(pc.logging.WARNING)
    anchor = pc.Reconstruction(args.stage / 'anchor/sparse/0')
    old = {im.image_id: im for im in anchor.images.values() if im.has_pose}
    with (args.stage / 'frames.csv').open(encoding='utf-8-sig', newline='') as handle:
        manifest = list(csv.DictReader(handle))
    last, selected = {}, []
    for row in manifest:
        if not row['source'].startswith('route_sample') and row['source'] != 'map_pillar.mp4':
            continue
        t = float(row['time'])
        if t - last.get(row['source'], -100.) >= args.interval:
            selected.append(row)
            last[row['source']] = t
    stable = {pid for pid, p in anchor.points3D.items() if p.track.length() >= 3 and 0 <= p.error <= 2.}
    trials = []
    with sqlite3.connect((args.stage / 'database.db').as_uri()+'?mode=ro', uri=True) as db:
        ids = {name: ident for ident, name in db.execute('SELECT image_id,name FROM images')}
        wanted = {ids[row['name']] for row in selected}
        pairs = defaultdict(list)
        for pair_id, n in db.execute('SELECT pair_id,rows FROM two_view_geometries WHERE rows>=24'):
            a, b = pair_id//PAIR_BASE, pair_id%PAIR_BASE
            if a in wanted and b in old:
                pairs[a].append((n, b, pair_id, False))
            if b in wanted and a in old:
                pairs[b].append((n, a, pair_id, True))
        for row in selected:
            query = ids[row['name']]
            votes, refs = defaultdict(Counter), set()
            for _, ref_id, pair_id, reverse in sorted(pairs[query], reverse=True)[:12]:
                n, cols, data = db.execute('SELECT rows,cols,data FROM two_view_geometries WHERE pair_id=?', (pair_id,)).fetchone()
                matches = np.frombuffer(data, np.uint32).reshape(n, cols)
                if reverse:
                    matches = matches[:, ::-1]
                points2D = old[ref_id].points2D
                for qidx, ridx in matches:
                    observation = points2D[int(ridx)]
                    pid = observation.point3D_id
                    if pid in stable:
                        votes[int(qidx)][pid] += 1
                        refs.add(ref_id)
            associations = []
            for qidx, options in votes.items():
                ranked = options.most_common(2)
                if ranked[0][1] >= 2 and (len(ranked) == 1 or ranked[0][1] > ranked[1][1]):
                    associations.append((ranked[0][1], qidx, ranked[0][0]))
            # Never give one landmark multiple independent votes in PnP.
            kept, used = [], set()
            for support, qidx, pid in sorted(associations, reverse=True):
                if pid not in used:
                    kept.append((qidx, pid)); used.add(pid)
            trial = dict(source=row['source'], time_s=float(row['time']), image=row['name'],
                         old_reference_views=len(refs), correspondences=len(kept), fits={})
            if len(kept) < 30:
                trial['reason'] = 'insufficient_unambiguous_old_map_support'
                trials.append(trial)
                continue
            n, cols, data = db.execute('SELECT rows,cols,data FROM keypoints WHERE image_id=?', (query,)).fetchone()
            keypoints = np.frombuffer(data, np.float32).reshape(n, cols)[:, :2]
            xy = np.asarray([keypoints[qidx] for qidx, _ in kept], dtype=float)
            xyz = np.asarray([anchor.point3D(pid).xyz for _, pid in kept], dtype=float)
            template = anchor.camera(next(iter(old.values())).camera_id)
            for mode in ('fixed', 'fitted_focal'):
                camera = pc.Camera(model=template.model, width=template.width, height=template.height, params=template.params.copy())
                estimation = pc.AbsolutePoseEstimationOptions()
                estimation.estimate_focal_length = mode == 'fitted_focal'
                estimation.ransac.max_error = 3.
                estimation.ransac.min_num_trials = 50
                estimation.ransac.max_num_trials = 2000
                estimation.ransac.random_seed = 71
                estimation.ransac.num_threads = 1
                refinement = pc.AbsolutePoseRefinementOptions()
                refinement.refine_focal_length = mode == 'fitted_focal'
                result = pc.estimate_and_refine_absolute_pose(xy, xyz, camera, estimation, refinement)
                if result is None:
                    trial['fits'][mode] = None
                    continue
                pose = result['cam_from_world']
                mask = np.asarray(result['inlier_mask'], dtype=bool)
                predicted = camera.img_from_cam(pose * xyz)
                errors = np.linalg.norm(predicted-xy, axis=1)
                center = pose.inverse().translation
                trial['fits'][mode] = dict(focal_px=float(camera.params[0]), inliers=int(mask.sum()),
                    median_px=float(np.median(errors[mask])), center=center.tolist(),
                    inlier_image_span=(np.ptp(xy[mask], axis=0)/np.asarray([camera.width, camera.height])).tolist())
            trials.append(trial)
    summary = []
    for source in dict.fromkeys(r['source'] for r in selected):
        values = []
        for trial in trials:
            fit = trial['fits'].get('fitted_focal')
            if trial['source'] == source and fit and fit['inliers'] >= 50 and min(fit['inlier_image_span']) >= .25:
                values.append(fit['focal_px'])
        summary.append(dict(source=source, well_supported_queries=len(values),
                            fitted_focal_p10_p50_p90=np.percentile(values, [10,50,90]).tolist() if values else None))
    report = dict(limitation='Old-map correspondence diagnostic only; no independent physical calibration or accuracy ground truth.',
                  summary=summary, queries=trials)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    save_json(args.output, report)
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
