"""Read-only candidate-model audit for all mapping recordings.

Required manifest CSV columns: name,frame,time,source,source_id. Retain ALL
sampled rows, including unregistered frames. Run after the model writer closes.
Optional loop-pair CSV columns: name_a,name_b (for proposed visual revisits,
including pairs separated by drift). No poses are filtered, smoothed, or changed.
Every input source is mapping data, never an independent accuracy test.
"""
import argparse
import collections
import csv
from functools import lru_cache
import hashlib
import json
import math
from pathlib import Path
import re
import sys

import numpy as np
from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "app"))
from builder.trajectory_quality import trajectory_diagnostics


def validate_records(records):
    names, source_ids, labels = set(), {}, {}
    grouped = collections.defaultdict(list)
    for name, frame, stamp, source, sid in records:
        if not name or not source or name in names:
            raise ValueError("Manifest needs unique nonempty image names and nonempty sources")
        if frame < 0 or sid < 0 or not math.isfinite(stamp) or stamp < 0:
            raise ValueError("Manifest frame/source IDs and finite timestamps must be nonnegative")
        if source_ids.setdefault(source, sid) != sid or labels.setdefault(sid, source) != source:
            raise ValueError("Manifest source names and source IDs must have a one-to-one mapping")
        names.add(name)
        grouped[source].append((name, frame, stamp, source, sid))
    if not records:
        raise ValueError("Manifest contains no sampled frames")
    for rows in grouped.values():
        rows.sort(key=lambda r: r[2])
        if any(b[2] <= a[2] for a, b in zip(rows, rows[1:])):
            raise ValueError("Each source needs strictly increasing sampled timestamps")
    return grouped


def read_manifest(path):
    with Path(path).open(encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle)
        if not set(("name", "frame", "time", "source", "source_id")) <= set(reader.fieldnames or ()):
            raise ValueError("Manifest requires name,frame,time,source,source_id")
        rows = [(r["name"], int(r["frame"]), float(r["time"]), r["source"], int(r["source_id"])) for r in reader]
    validate_records(rows)
    return rows


def missing_intervals(rows, registered):
    result, start = [], None
    for i in range(len(rows) + 1):
        missing = i < len(rows) and rows[i][0] not in registered
        if missing and start is None:
            start = i
        if not missing and start is not None:
            result.append(dict(first_missing_name=rows[start][0], last_missing_name=rows[i-1][0],
                first_missing_s=rows[start][2], last_missing_s=rows[i-1][2], samples=i-start,
                registered_before_s=rows[start-1][2] if start else None,
                registered_after_s=rows[i][2] if i < len(rows) else None,
                endpoint_missing=start == 0 or i == len(rows)))
            start = None
    return result


def projection_from_images(images, coordinates=None, vertical=None):
    centers = np.array([im.projection_center() for im in images.values()])
    if coordinates is not None:
        basis, origin = np.asarray(coordinates["basis"], float), np.asarray(coordinates["origin"], float)
        if basis.shape != (2, 3) or origin.shape != (3,) or not np.isfinite(basis).all() or not np.isfinite(origin).all() or not np.allclose(basis @ basis.T, np.eye(2), atol=1e-4):
            raise ValueError("Display coordinates need a finite orthonormal 2x3 basis and 3D origin")
        return dict(basis=basis.tolist(), origin=origin.tolist(), up=np.cross(*basis).tolist(),
                    method="provided coordinate frame; caller must ensure model alignment")
    ups = np.array([-im.cam_from_world().rotation.matrix()[1] for im in images.values()])
    up = np.asarray(vertical["world_up"], float) if vertical is not None else np.median(ups, axis=0)
    if up.shape != (3,) or not np.isfinite(up).all() or np.linalg.norm(up) < 1e-8:
        raise ValueError("Cannot estimate a display vertical; provide --vertical or --coordinates")
    up = up / np.linalg.norm(up)
    axis = np.array([1., 0., 0.]) if abs(up[0]) < .9 else np.array([0., 1., 0.])
    horizontal = axis - up * np.dot(axis, up)
    horizontal /= np.linalg.norm(horizontal)
    return dict(basis=[horizontal.tolist(), np.cross(up, horizontal).tolist()],
                origin=np.median(centers, axis=0).tolist(), up=up.tolist(),
                method="provided vertical" if vertical is not None else "median camera-up estimate for display only",
                camera_up_scatter_p90_deg=float(np.percentile(np.degrees(np.arccos(np.clip(ups @ up, -1, 1))), 90)))


def audit_model(rec, records, *, projection=None, loop_pairs=(), config=None):
    grouped = validate_records(records)
    rows_by_name = {r[0]: r for r in records}
    registered = {im.name: im for im in rec.images.values() if im.has_pose}
    images = {name: im for name, im in registered.items() if name in rows_by_name}
    if not images:
        raise ValueError("No manifest poses registered in the candidate model")
    centers = {name: np.asarray(im.projection_center(), float) for name, im in images.items()}
    if not all(c.shape == (3,) and np.isfinite(c).all() for c in centers.values()):
        raise ValueError("Non-finite or malformed camera centers; candidate geometry is invalid")
    projection = projection or projection_from_images(images)
    basis, origin, up = (np.asarray(projection[k], float) for k in ("basis", "origin", "up"))
    xy = {name: basis @ (p-origin) for name, p in centers.items()}
    extent = float(np.ptp(np.array(list(centers.values())), axis=0).max())
    settings = dict(context_frames=2, min_shared_points=20, min_loop_separation_s=8.,
                    loop_samples_per_source=80, max_loops_per_source_pair=3,
                    loop_radius=max(.025 * extent, 1e-6))
    settings.update(config or {})
    if any(settings[k] < 1 for k in ("context_frames", "min_shared_points", "loop_samples_per_source", "max_loops_per_source_pair")) or any(not math.isfinite(settings[k]) or settings[k] <= 0 for k in ("loop_radius", "min_loop_separation_s")):
        raise ValueError("Audit context/sample limits and loop search radius must be positive")
    source_by_image_id = {im.image_id: rows_by_name[name][3] for name, im in images.items()}

    @lru_cache(maxsize=512)
    def point_ids(name):
        return frozenset(int(p.point3D_id) for p in images[name].points2D if p.has_point3D())

    @lru_cache(maxsize=8192)
    def point_sources(pid):
        return frozenset(source_by_image_id[e.image_id] for e in rec.points3D[pid].track.elements if e.image_id in source_by_image_id)

    def evidence(a, b, context_a, context_b):
        pa, pb = point_ids(a), point_ids(b)
        common = pa & pb
        context_common = set().union(*(point_ids(n) for n in context_a)) & set().union(*(point_ids(n) for n in context_b))
        pair_sources = {rows_by_name[a][3], rows_by_name[b][3]}
        errors = [float(rec.points3D[p].error) for p in common if math.isfinite(float(rec.points3D[p].error)) and rec.points3D[p].error >= 0]
        return dict(direct_shared_points=len(common), shared_fraction_of_smaller_view=len(common)/max(1, min(len(pa), len(pb))),
                    context_shared_points=len(context_common), context_names_before=context_a, context_names_after=context_b,
                    shared_points_seen_by_other_sources=sum(bool(point_sources(p)-pair_sources) for p in common),
                    shared_point_error_p50_p90_px=np.percentile(errors, [50, 90]).tolist() if errors else None,
                    shared_points_error_le_2px=sum(e <= 2 for e in errors), example_shared_point_ids=sorted(common)[:12],
                    limitation="Common tracks and point errors come from this same model; they are not independent accuracy evidence")

    sources, pose_indices = {}, {}
    context_size = int(settings["context_frames"])
    for index, (source, rows) in enumerate(grouped.items()):
        good = [r for r in rows if r[0] in images]
        sampled_index = {r[0]: i for i, r in enumerate(rows)}
        pose_indices.update({r[0]: (source, i) for i, r in enumerate(good)})
        quality = trajectory_diagnostics(rec, rows) if len(good) >= 3 else dict(registered=len(good), usable_continuity=False, severe_jump_count=0, severe_jump_start_times_s=[], worst_intervals=[], error="Fewer than three registered poses")
        severe = set(quality["severe_jump_start_times_s"])
        cadence = float(np.median(np.diff([r[2] for r in rows]))) if len(rows) > 1 else None
        limit = max(.85, 1.5*cadence) if cadence is not None else .85
        poses = [dict(name=r[0], time_s=r[2], frame=r[1], xyz=centers[r[0]].tolist(), xy=xy[r[0]].tolist(),
                      height=float(up @ (centers[r[0]]-origin))) for r in good]
        segments = []
        for a, b in zip(good, good[1:]):
            flags = []
            if a[2] in severe:
                flags.append("severe_jump")
            if sampled_index[b[0]] != sampled_index[a[0]] + 1:
                flags.append("missing_samples")
            if b[2]-a[2] > limit:
                flags.append("time_gap")
            distance = float(np.linalg.norm(centers[b[0]]-centers[a[0]]))
            segments.append(dict(a=a[0], b=b[0], time_a=a[2], time_b=b[2], duration_s=b[2]-a[2],
                                 distance_3d=distance, speed_3d=distance/(b[2]-a[2]), flags=flags))
        contexts = []
        worst_names = {(r["a"], r["b"]) for r in quality["worst_intervals"]}
        for i, segment in enumerate(segments):
            if (segment["a"], segment["b"]) in worst_names or "severe_jump" in segment["flags"]:
                before = [r[0] for r in good[max(0, i-context_size):i+1]]
                after = [r[0] for r in good[i+1:i+2+context_size]]
                contexts.append(dict(segment, evidence=evidence(segment["a"], segment["b"], before, after)))
        slug = re.sub(r"[^A-Za-z0-9_.-]+", "_", Path(source).stem)
        sources[source] = dict(source_id=rows[0][4], role="mapping", sampled=len(rows), registered=len(good),
            registration_rate=len(good)/len(rows), first_registered_s=good[0][2] if good else None,
            last_registered_s=good[-1][2] if good else None, sampled_end_s=rows[-1][2], cadence_median_s=cadence,
            missing_intervals=missing_intervals(rows, images), quality=quality, poses=poses, segments=segments,
            worst_interval_context=contexts, plot_file=f"source_{index:02d}_{slug}.png")

    proposed, seen = [], set()
    for a, b in loop_pairs:
        if a not in rows_by_name or b not in rows_by_name or a == b:
            raise ValueError(f"Loop pair needs two different manifest image names: {a}, {b}")
        key = tuple(sorted((a, b)))
        if key not in seen:
            proposed.append((a, b, "provided_pair")); seen.add(key)
    sampled = {}
    for source, data in sources.items():
        poses = data["poses"]
        ids = np.linspace(0, len(poses)-1, min(len(poses), int(settings["loop_samples_per_source"])), dtype=int) if poses else []
        sampled[source] = [poses[i] for i in ids]
    labels = list(sources)
    for ia, sa in enumerate(labels):
        aa = sampled[sa]
        if not aa:
            continue
        for sb in labels[ia:]:
            bb = sampled[sb]
            if not bb:
                continue
            distances = np.linalg.norm(np.array([p["xy"] for p in aa])[:, None, :] - np.array([p["xy"] for p in bb])[None, :, :], axis=2)
            selected_times = []
            for flat in np.argsort(distances, axis=None):
                ai, bi = np.unravel_index(flat, distances.shape)
                if distances[ai, bi] > settings["loop_radius"] or len(selected_times) >= settings["max_loops_per_source_pair"]:
                    break
                a, b = aa[ai], bb[bi]
                if sa == sb and abs(a["time_s"]-b["time_s"]) < settings["min_loop_separation_s"]:
                    continue
                key = tuple(sorted((a["name"], b["name"])))
                if key in seen or any(abs(a["time_s"]-ta) < 2 and abs(b["time_s"]-tb) < 2 for ta, tb in selected_times):
                    continue
                proposed.append((a["name"], b["name"], "sampled_spatial_proximity"))
                seen.add(key); selected_times.append((a["time_s"], b["time_s"]))
    loops = []
    for a, b, kind in proposed:
        item = dict(a=a, b=b, source_a=rows_by_name[a][3], source_b=rows_by_name[b][3], time_a=rows_by_name[a][2], time_b=rows_by_name[b][2],
                    origin=kind, independently_verified=False, human_confirmed=False)
        if a not in images or b not in images:
            loops.append(dict(item, assessment="unregistered_pose", context_flags=[], evidence=None))
            continue
        context, flags = [], set()
        for name in (a, b):
            source, i = pose_indices[name]
            poses, segments = sources[source]["poses"], sources[source]["segments"]
            lo, hi = max(0, i-context_size), min(len(poses), i+context_size+1)
            context.append([p["name"] for p in poses[lo:hi]])
            flags.update(flag for segment in segments[lo:max(lo, hi-1)] for flag in segment["flags"])
        shared = evidence(a, b, *context)
        distance = float(np.linalg.norm(centers[a]-centers[b]))
        assessment = ("adjacent_frames_not_revisit" if item["source_a"] == item["source_b"] and abs(item["time_a"]-item["time_b"]) < settings["min_loop_separation_s"] else
                      "context_discontinuity" if flags else
                      "insufficient_shared_points" if shared["direct_shared_points"] < settings["min_shared_points"] else
                      "shared_view_without_spatial_return" if distance > settings["loop_radius"] else
                      "internal_evidence_consistent")
        loops.append(dict(item, assessment=assessment, context_flags=sorted(flags), evidence=shared,
                          camera_distance_3d=distance, horizontal_distance=float(np.linalg.norm(xy[a]-xy[b])),
                          height_difference=float(abs(up @ (centers[a]-centers[b])))))
    error = float(rec.compute_mean_reprojection_error())
    return dict(schema_version=1, roles={s:"mapping" for s in sources}, independent_query_sources=[],
        projection=projection, settings=settings, units="monocular arbitrary", sampled=len(records), registered=len(images), source_count=len(sources),
        registration_complete=len(images)==len(records), manifest_covers_all_registered=set(registered)==set(images),
        unmanifested_registered_names=sorted(set(registered)-set(images)), landmarks=len(rec.points3D),
        mean_reprojection_px=error if math.isfinite(error) else None, sources=sources, loop_candidates=loops,
        loop_assessment_counts=dict(collections.Counter(c["assessment"] for c in loops)),
        continuity_screen_passed=all(s["quality"]["usable_continuity"] for s in sources.values()),
        publication_decision="Not decided: candidate requires geometry and coverage review; this audit never publishes or quarantines poses",
        limitations=["All sources are mapping inputs; no ground-truth or independent localization accuracy is measured.",
                     "Trajectory quality is a discontinuity screen, not proof of globally correct geometry or walkability.",
                     "Loop checks use this model's own tracks/poses. They are consistency evidence, not independent loop verification.",
                     "Automatic loop candidates are a bounded spatial sample and can miss drifted or texture-poor revisits; supply --loop-pairs to inspect specific hypotheses.",
                     "Plots retain all finite recovered positions and show anomalous/missing intervals explicitly; no smoothing or outlier masking is applied."])


def render_report(report, output):
    output = Path(output); output.mkdir(parents=True, exist_ok=True)
    palette = ["#216d9e", "#d48325", "#278766", "#9163a5", "#ba5c6a", "#688a26"]
    try:
        font = ImageFont.truetype("C:/Windows/Fonts/msyh.ttc", 17)
        small = ImageFont.truetype("C:/Windows/Fonts/msyh.ttc", 13)
    except OSError:
        font = small = ImageFont.load_default()
    all_poses = [p for s in report["sources"].values() for p in s["poses"]]
    def picture(selected, target, title):
        poses = [p for s in selected.values() for p in s["poses"]] or all_poses
        points = np.array([p["xy"] for p in poses]); middle = (points.min(axis=0)+points.max(axis=0))/2
        extent = max(float(np.ptp(points, axis=0).max()), 1e-6); scale = 770/extent
        image = Image.new("RGB", (1200, 1100), "#fcfdfb"); draw = ImageDraw.Draw(image)
        def px(p): return tuple((np.array(p)-middle)*[scale,-scale]+[600,510])
        for index, (source, data) in enumerate(selected.items()):
            color = palette[index % len(palette)]; by_name = {p["name"]:p for p in data["poses"]}
            for edge in data["segments"]:
                a, b = np.array(px(by_name[edge["a"]]["xy"])), np.array(px(by_name[edge["b"]]["xy"]))
                if edge["flags"]:
                    tint = "#c32d36" if "severe_jump" in edge["flags"] else "#a96613"
                    for k in range(0, 20, 2): draw.line([tuple(a+(b-a)*k/20), tuple(a+(b-a)*(k+1)/20)], fill=tint, width=3)
                    draw.ellipse((b[0]-4,b[1]-4,b[0]+4,b[1]+4), outline=tint, width=2)
                    if len(selected)==1 or "severe_jump" in edge["flags"]:
                        draw.text(tuple((a+b)/2+[5,5]), f"{edge['time_a']:.2f}s", font=small, fill=tint, stroke_width=1, stroke_fill="white")
                else:
                    draw.line([tuple(a),tuple(b)], fill=color, width=2)
            for p in data["poses"]:
                x,y=px(p["xy"]);draw.ellipse((x-1,y-1,x+1,y+1),fill=color)
            x,y = 25+(index%3)*390, 945+(index//3)*21
            draw.text((x,y), f"{source}: {data['registered']}/{data['sampled']}", font=small, fill=color)
        draw.text((25,15), title, font=font, fill="#183d43")
        draw.text((25,44), "All mapping inputs | raw camera centers | arbitrary scale | no ground truth", font=small, fill="#576d70")
        draw.text((25,67), "Red dashed: severe jump. Brown dashed: missing/time-gap interval, not a navigable connection.", font=small, fill="#576d70")
        draw.text((25,1070), f"Displayed extent {extent:.5g} units; no smoothing, masking, or route-graph construction.", font=small, fill="#576d70")
        image.save(output/target)
    picture(report["sources"], "overview.png", "All-recordings candidate geometry / 全部录像候选模型")
    for source, data in report["sources"].items():
        picture({source:data}, data["plot_file"], f"{source} | registered {data['registered']}/{data['sampled']} | severe jumps {data['quality']['severe_jump_count']}")


def digest(path):
    with Path(path).open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model",type=Path,required=True)
    parser.add_argument("--manifest",type=Path,required=True)
    display=parser.add_mutually_exclusive_group()
    display.add_argument("--coordinates",type=Path)
    display.add_argument("--vertical",type=Path)
    parser.add_argument("--loop-pairs",type=Path,help="Optional CSV name_a,name_b for specific revisit hypotheses")
    parser.add_argument("--loop-radius",type=float,help="Arbitrary-unit candidate search radius, never a navigation tolerance")
    parser.add_argument("--output",type=Path,default=ROOT/"results/all_videos_20261203")
    args=parser.parse_args()
    model, output = args.model.resolve(), args.output.resolve()
    if output == model or model in output.parents:
        raise ValueError("Diagnostic output must not modify the input model directory")
    import pycolmap
    rec=pycolmap.Reconstruction(model);records=read_manifest(args.manifest)
    images={im.name:im for im in rec.images.values() if im.has_pose}
    load=lambda path:json.loads(path.read_text(encoding="utf-8-sig")) if path else None
    projection=projection_from_images(images,load(args.coordinates),load(args.vertical))
    pairs=[]
    if args.loop_pairs:
        with args.loop_pairs.open(encoding="utf-8-sig",newline="") as handle:
            pairs=[(r["name_a"],r["name_b"]) for r in csv.DictReader(handle)]
    report=audit_model(rec,records,projection=projection,loop_pairs=pairs,
                       config={"loop_radius":args.loop_radius} if args.loop_radius is not None else None)
    report["inputs"]=dict(model=str(model),manifest=str(args.manifest.resolve()),manifest_sha256=digest(args.manifest),
        model_file_sha256={p.name:digest(p) for p in sorted(model.glob("*.bin"))},
        loop_pairs=str(args.loop_pairs.resolve()) if args.loop_pairs else None)
    output.mkdir(parents=True,exist_ok=True)
    (output/"audit.json").write_text(json.dumps(report,ensure_ascii=False,indent=2,allow_nan=False),encoding="utf-8")
    render_report(report,output)
    print(json.dumps(dict(output=str(output),sampled=report["sampled"],registered=report["registered"], source_count=report["source_count"],
        registration_complete=report["registration_complete"], manifest_covers_all_registered=report["manifest_covers_all_registered"],
        continuity_screen_passed=report["continuity_screen_passed"],
        sources={s:dict(sampled=d["sampled"],registered=d["registered"],registration_rate=d["registration_rate"],
                       severe_times=d["quality"]["severe_jump_start_times_s"]) for s,d in report["sources"].items()},
        loop_assessment_counts=report["loop_assessment_counts"],publication_decision=report["publication_decision"]),ensure_ascii=False,indent=2))


if __name__ == "__main__":
    main()
