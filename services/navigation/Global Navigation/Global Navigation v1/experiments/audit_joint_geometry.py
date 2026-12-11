"""Read-only joint-map audit; run only after the reconstruction writer finishes.

Both route_sample videos are mapping inputs. This checks internal geometry and
provenance, never independent localization accuracy or physical free space.
Only diagnostic JSON/PNG outputs are written; model poses are never changed.
"""
import argparse
import collections
import csv
import hashlib
import json
from pathlib import Path
import sys

import numpy as np
import pycolmap
from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "app"))
from builder.trajectory_quality import trajectory_diagnostics

NEW_SOURCES = ("route_sample1.mp4", "route_sample2.mp4")


def missing_intervals(rows, registered):
    """Keep every sampled row, including missing endpoints and interior frames."""
    result = []
    start = None
    for i in range(len(rows) + 1):
        absent = i < len(rows) and rows[i][0] not in registered
        if absent and start is None:
            start = i
        if not absent and start is not None:
            before = rows[start - 1] if start else None
            after = rows[i] if i < len(rows) else None
            result.append(dict(first_missing_name=rows[start][0], last_missing_name=rows[i-1][0],
                               first_missing_s=rows[start][2], last_missing_s=rows[i-1][2],
                               missing_samples=i-start,
                               registered_before_s=before[2] if before else None,
                               registered_after_s=after[2] if after else None,
                               endpoint_missing=before is None or after is None))
            start = None
    return result


def quantiles(values):
    return [float(x) for x in np.quantile(values, [0, .5, .9, 1])] if values else []


def point_ids(image):
    return {int(point.point3D_id) for point in image.points2D if point.has_point3D()}


def draw_overlay(output, source_rows, images, anchor_images, basis, origin, quality):
    coords = {name: basis @ (im.projection_center() - origin) for name, im in images.items()}
    points = np.asarray(list(coords.values()))
    low, high = points.min(axis=0), points.max(axis=0)
    scale = 800 / max(float(np.ptp(points, axis=0).max()), 1e-9)
    middle = (low + high) / 2
    picture = Image.new("RGB", (1200, 1070), "#fbfcfa")
    draw = ImageDraw.Draw(picture)
    font = ImageFont.truetype("C:/Windows/Fonts/arial.ttf", 18)
    small = ImageFont.truetype("C:/Windows/Fonts/arial.ttf", 14)
    def px(point):
        return tuple((np.asarray(point) - middle) * [scale, -scale] + [600, 530])
    colors = {NEW_SOURCES[0]: "#d67e19", NEW_SOURCES[1]: "#168c94"}
    for source in sorted(source_rows, key=lambda s: s in NEW_SOURCES):
        rows = source_rows[source]
        bad_times = set(quality[source].get("severe_jump_start_times_s", []))
        cadence = float(np.median(np.diff([r[2] for r in rows]))) if len(rows) > 1 else .85
        for a, b in zip(rows, rows[1:]):
            if a[0] not in coords or b[0] not in coords:
                continue
            start, end = np.asarray(px(coords[a[0]])), np.asarray(px(coords[b[0]]))
            if a[2] in bad_times or b[2] - a[2] > max(.85, 1.5 * cadence):
                for k in range(0, 20, 2):
                    draw.line([tuple(start + (end-start)*k/20), tuple(start + (end-start)*(k+1)/20)], fill="#b32b30", width=2)
                if a[2] in bad_times:
                    center = (start + end) / 2
                    offset = -20 if source == NEW_SOURCES[0] else 14
                    label = "route1" if source == NEW_SOURCES[0] else "route2" if source == NEW_SOURCES[1] else source
                    draw.text((center[0], center[1] + offset), f"{label}: {a[2]:.2f}s", font=small, fill="#a3282d", stroke_width=1, stroke_fill="white")
            else:
                draw.line([tuple(start), tuple(end)], fill=colors.get(source, "#c5cdca"), width=3 if source in NEW_SOURCES else 1)
        if source in NEW_SOURCES:
            kept = [r for r in rows if r[0] in coords]
            for row, label in ((kept[0], "start"), (kept[-1], "end")) if kept else ():
                x, y = px(coords[row[0]])
                draw.ellipse((x-5,y-5,x+5,y+5), fill=colors[source])
                draw.text((x+7,y+4), f"{source} {label} {row[2]:.2f}s", font=small, fill=colors[source], stroke_width=1, stroke_fill="white")
    draw.text((25, 18), "Joint raw geometry: old anchor + route1 + route2 (all mapping inputs)", font=font, fill="#153b3d")
    draw.text((25, 46), "Old coordinate basis; arbitrary scale. Red dashes mark detected discontinuities. Missing samples are not bridged.", font=small, fill="#566868")
    for i, (label, color) in enumerate((("Old anchored recordings", "#9aa9a3"), ("route_sample1 mapping", colors[NEW_SOURCES[0]]), ("route_sample2 mapping", colors[NEW_SOURCES[1]]))):
        draw.line([(30+i*390, 990), (60+i*390, 990)], fill=color, width=4)
        draw.text((70+i*390, 980), label, font=small, fill=color)
    draw.text((25, 1025), "Internal reconstruction evidence only: no pose ground truth, independent query, or obstacle-clearance claim.", font=small, fill="#566868")
    picture.save(output)


def audit(stage, anchor, coordinates, output, primary):
    # The caller waits for writer completion; never inspect/modify an active model.
    model = stage / "sparse/0"
    rec = pycolmap.Reconstruction(model)
    old = pycolmap.Reconstruction(anchor)
    images = {im.name: im for im in rec.images.values() if im.has_pose}
    old_images = {im.name: im for im in old.images.values() if im.has_pose}
    raw_coordinates = coordinates.read_bytes()
    layout = json.loads(raw_coordinates)
    basis, origin = np.asarray(layout["basis"]), np.asarray(layout["origin"])
    vertical = np.cross(basis[0], basis[1])
    with (stage / "frames.csv").open(encoding="utf-8-sig", newline="") as handle:
        rows = [(r["name"], int(r["frame"]), float(r["time"]), r["source"], int(r["source_id"])) for r in csv.DictReader(handle)]
    grouped = collections.defaultdict(list)
    for row in rows:
        grouped[row[3]].append(row)
    for entries in grouped.values():
        entries.sort(key=lambda row: row[2])
    name_source = {r[0]: r[3] for r in rows}
    source_ids = {name: sorted({r[4] for r in entries}) for name, entries in grouped.items()}
    qualities = {}
    for source, entries in grouped.items():
        count = sum(r[0] in images for r in entries)
        qualities[source] = trajectory_diagnostics(rec, entries) if count >= 3 else dict(registered=count, usable_continuity=False, error="Fewer than three recovered poses")
    missing_old = sorted(set(old_images) - set(images))
    matrix_deltas, center_deltas = [], []
    for name in old_images.keys() & images.keys():
        matrix_deltas.append(float(np.abs(old_images[name].cam_from_world().matrix() - images[name].cam_from_world().matrix()).max()))
        center_deltas.append(float(np.linalg.norm(old_images[name].projection_center() - images[name].projection_center())))
    new_views = {name: im for name, im in images.items() if name_source.get(name) in NEW_SOURCES}
    new_points = {name: point_ids(im) for name, im in new_views.items()}
    relevant = set().union(*new_points.values()) if new_points else set()
    image_sources = {im.image_id: name_source.get(name, "unknown") for name, im in images.items()}
    anchored_ids = {images[name].image_id for name in old_images if name in images}
    visibility = {}
    point_motion = []
    for pid in relevant:
        point = rec.points3D[pid]
        track = point.track.elements
        all_sources = {image_sources.get(e.image_id, "unknown") for e in track}
        old_sources = {image_sources.get(e.image_id, "unknown") for e in track if e.image_id in anchored_ids}
        visibility[pid] = (all_sources, old_sources)
        if pid in old.points3D:
            point_motion.append(float(np.linalg.norm(point.xyz - old.points3D[pid].xyz)))
    evidence = {}
    for name, ids in new_points.items():
        source = name_source[name]
        other_new = next(s for s in NEW_SOURCES if s != source)
        evidence[name] = dict(observed_landmarks=len(ids), old_anchor_landmarks=sum(bool(visibility[p][1]) for p in ids),
                              multiple_old_recording_landmarks=sum(len(visibility[p][1]) >= 2 for p in ids),
                              other_new_recording_landmarks=sum(other_new in visibility[p][0] for p in ids))
    sources = {}
    for source, entries in grouped.items():
        good = [r for r in entries if r[0] in images]
        cadence = float(np.median(np.diff([r[2] for r in entries]))) if len(entries) > 1 else None
        summary = dict(role="mapping", category="new mapping recording" if source in NEW_SOURCES else "old anchor recording", source_ids=source_ids[source],
                       sampled=len(entries), registered=len(good), cadence_median_s=cadence,
                       first_registered_s=good[0][2] if good else None, last_registered_s=good[-1][2] if good else None,
                       sampled_end_s=entries[-1][2], missing_intervals=missing_intervals(entries, images), quality=qualities[source])
        if source in NEW_SOURCES:
            summary["per_view_landmark_evidence"] = [dict(name=r[0], time_s=r[2], xy=(basis@(images[r[0]].projection_center()-origin)).tolist(),
                                                          height=float(vertical@(images[r[0]].projection_center()-origin)), **evidence[r[0]]) for r in good]
            summary["support_quantiles_min_median_p90_max"] = {key: quantiles([evidence[r[0]][key] for r in good]) for key in ("old_anchor_landmarks", "multiple_old_recording_landmarks", "other_new_recording_landmarks")}
            for interval in summary["quality"].get("worst_intervals", []):
                ids = new_points[interval["a"]] & new_points[interval["b"]]
                interval["consecutive_common_landmarks"] = len(ids)
                interval["consecutive_common_old_landmarks"] = sum(bool(visibility[p][1]) for p in ids)
        sources[source] = summary
    primary_rows = [r for r in grouped.get(primary, []) if r[0] in images]
    report = dict(model=str(model.resolve()), anchor=str(anchor.resolve()), coordinates=str(coordinates.resolve()),
                  coordinates_sha256=hashlib.sha256(raw_coordinates).hexdigest(), coordinate_basis=basis.tolist(), vertical=vertical.tolist(),
                  roles={s:"mapping" for s in grouped}, independent_query_sources=[], source2_is_mapping=True,
                  old_anchor=dict(expected_registered=3141, baseline_registered=len(old_images), retained_registered=len(old_images)-len(missing_old),
                                  missing_camera_names=missing_old, max_camera_matrix_delta=max(matrix_deltas,default=None),
                                  max_camera_center_delta=max(center_deltas,default=None),
                                  all_3141_fixed=len(old_images)==3141 and not missing_old and max(matrix_deltas,default=float('inf'))<=1e-9,
                                  visible_original_point_motion_min_median_p90_max=quantiles(point_motion)),
                  total_registered=len(images), total_landmarks=rec.num_points3D(),
                  mean_reprojection_px=rec.compute_mean_reprojection_error(), sources=sources,
                  primary_source=primary, proposed_primary_end=dict(name=primary_rows[-1][0],time_s=primary_rows[-1][2],xy=(basis@(images[primary_rows[-1][0]].projection_center()-origin)).tolist()) if primary_rows else None,
                  usable_internal_continuity=all(q["usable_continuity"] for q in qualities.values()),
                  publication_decision="Manual evidence review required; this helper does not accept, quarantine, or publish poses",
                  limitation="All recordings are mapping inputs. Common tracks depend on this reconstruction and do not independently prove geometry, scale, walkability, or query accuracy.")
    output.mkdir(parents=True, exist_ok=True)
    (output/"joint-geometry-independent-audit.json").write_text(json.dumps(report,ensure_ascii=False,indent=2),encoding="utf-8")
    draw_overlay(output/"joint-trajectories-old-frame.png", grouped, images, old_images, basis, origin, qualities)
    compact = dict(old_anchor=report["old_anchor"], total_registered=report["total_registered"], usable_internal_continuity=report["usable_internal_continuity"],
                   sources={s:{k:v for k,v in q.items() if k not in ("quality", "per_view_landmark_evidence")} | dict(severe_jump_count=q["quality"].get("severe_jump_count"), severe_jump_times=q["quality"].get("severe_jump_start_times_s")) for s,q in sources.items()})
    print(json.dumps(compact,ensure_ascii=False,indent=2))
    return report


if __name__ == "__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage",type=Path,default=ROOT/".cache/anchor_route_samples/reconstruction")
    parser.add_argument("--anchor",type=Path,default=ROOT/".cache/anchor_route_sample1/reconstruction/anchor/sparse/0")
    parser.add_argument("--coordinates",type=Path,default=ROOT.parent.parent/"Fixed-Route Navigation/Fixed-Route Navigation v1/map/coordinates.json")
    parser.add_argument("--output",type=Path,default=ROOT/".cache/anchor_route_samples/independent_audit")
    parser.add_argument("--primary",default=NEW_SOURCES[0])
    args=parser.parse_args()
    audit(args.stage,args.anchor,args.coordinates,args.output,args.primary)
