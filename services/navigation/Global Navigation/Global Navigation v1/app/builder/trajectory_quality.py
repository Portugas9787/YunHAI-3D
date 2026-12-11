"""Audit time-ordered camera motion before publishing a navigation map."""
import numpy as np


def trajectory_diagnostics(reconstruction, records):
    source_ids = {row[4] for row in records if len(row) > 4}
    if len(source_ids) > 1:
        per_source = {str(source_id): trajectory_diagnostics(
            reconstruction, [row for row in records if row[4] == source_id])
            for source_id in sorted(source_ids)}
        return dict(registered=sum(q["registered"] for q in per_source.values()),
                    units="monocular arbitrary", per_source=per_source,
                    severe_jump_count=sum(q["severe_jump_count"] for q in per_source.values()),
                    severe_jump_start_times_s=[t for q in per_source.values()
                                               for t in q["severe_jump_start_times_s"]],
                    usable_continuity=all(q["usable_continuity"] for q in per_source.values()))
    times_by_name = {row[0]: float(row[2]) for row in records}
    images = sorted((im for im in reconstruction.images.values()
                     if im.has_pose and im.name in times_by_name),
                    key=lambda im: times_by_name[im.name])
    if len(images) < 3:
        raise ValueError("Too few reconstructed poses for a trajectory audit")
    times = np.asarray([times_by_name[im.name] for im in images])
    centers = np.stack([im.projection_center() for im in images])
    intervals = np.diff(times)
    distances = np.linalg.norm(np.diff(centers, axis=0), axis=1)
    if np.any(intervals <= 0) or not np.isfinite(centers).all():
        raise ValueError("Trajectory poses need finite coordinates and increasing timestamps")
    speeds = distances / intervals
    d50, d95, d99 = np.percentile(distances, [50, 95, 99])
    v50, v95, v99 = np.percentile(speeds, [50, 95, 99])
    # Scale invariant: isolated boundary jumps must exceed both the walk's high
    # speed range and ten ordinary steps. Distance P95 mixes displacement with
    # sample cadence: long normal intervals must not hide a short, fast jump.
    # This does not assert metric accuracy or detect every smooth scale drift.
    bad = np.flatnonzero((speeds > max(4 * v95, 10 * v50, 1e-9))
                         & (distances > max(10 * d50, 1e-9)))
    blocks = []
    for start in np.arange(times[0], times[-1], 20.):
        mask = (times[:-1] >= start) & (times[:-1] < start + 20.)
        if mask.sum() >= 8:
            blocks.append(dict(start_s=float(start), end_s=float(min(start + 20., times[-1])),
                               intervals=int(mask.sum()), median_speed=float(np.median(speeds[mask])),
                               median_step=float(np.median(distances[mask]))))
    jumps = [dict(a=images[i].name, b=images[i + 1].name,
                  time_a=float(times[i]), time_b=float(times[i + 1]),
                  duration_s=float(intervals[i]), distance=float(distances[i]), speed=float(speeds[i]))
             for i in np.argsort(-speeds)[:12]]
    moving_blocks = [b["median_speed"] for b in blocks if b["median_speed"] > max(.25 * v50, 1e-9)]
    block_ratio = max(moving_blocks) / min(moving_blocks) if len(moving_blocks) > 1 else None
    return dict(registered=len(images), units="monocular arbitrary",
                step_p50_p95_p99_max=[float(v) for v in (d50, d95, d99, distances.max())],
                speed_p50_p95_p99_max=[float(v) for v in (v50, v95, v99, speeds.max())],
                maximum_gap_s=float(intervals.max()), worst_intervals=jumps,
                blocks_20s=blocks, moving_block_median_speed_ratio=block_ratio,
                block_scale_warning=block_ratio is not None and block_ratio > 8,
                severe_jump_count=len(bad),
                severe_jump_start_times_s=[float(times[i]) for i in bad],
                usable_continuity=not len(bad),
                limitation="Continuity screening only; no independent metric accuracy or traversability validation")


def require_continuous_trajectory(quality):
    if not quality["usable_continuity"]:
        times = ", ".join(f"{t:.2f}s" for t in quality["severe_jump_start_times_s"])
        raise ValueError(f"Reconstruction has severe camera-position discontinuities near {times}. "
                         "The staged model is retained for investigation; do not publish it for navigation.")
