"""Read-only analysis of completed live probes; never starts localization.

Usage: .venv/Scripts/python experiments/analyze_channel_stability.py [RUNS_DIR]
       ... --run-dir OLD_PROBE --output-dir .cache/stability-analysis-smoke

Default output is RUNS_DIR/summary.json and RUNS_DIR/intervals/*.json.
Display-only metadata is excluded from equality; all raw nodes/edges must match.
Only complete successful probes enter the report. Raw evidence is never edited.
Availability, continuity candidates and repeatability are not accuracy: no truth
poses, metric scale, browser rendering or navigational correctness is measured.
"""
import argparse
from collections import Counter
import csv
from datetime import datetime, timezone
import hashlib
import importlib.util
import json
import math
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location(
    "holdout_availability", ROOT / "experiments/evaluate_holdout_replay_20261204.py")
availability = importlib.util.module_from_spec(spec)
spec.loader.exec_module(availability)
MODES = ("confirmed", "continued", "held", "unavailable", "missing")
DEFAULT_RUNS = ("video2", "video4", "video7_a", "route_sample2", "video7_b")


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8-sig"))


def sha(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def artifact(path):
    path = Path(path).resolve()
    return dict(path=str(path), sha256=sha(path), bytes=path.stat().st_size)


def save(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    temporary.replace(path)


def pct(count, total):
    return 100.0 * count / total if total else None


def finite(value):
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)


def project(vector, basis):
    return [sum(float(a) * float(b) for a, b in zip(axis, vector)) for axis in basis]


def position_xy(row, layout):
    return project([float(row["c" + axis]) - origin for axis, origin in zip("xyz", layout["origin"])], layout["basis"])


def yaw(row, layout):
    prefix = "f" if availability.classify(row) == "position_and_heading" else "heading_only_f"
    if any(row.get(prefix + axis) in (None, "") for axis in "xyz"):
        return None
    direction = project([float(row[prefix + axis]) for axis in "xyz"], layout["basis"])
    if math.hypot(*direction) < math.sin(math.radians(10)):
        return None
    return math.degrees(math.atan2(direction[0], direction[1]))


def wrapped(degrees):
    return (degrees + 180.0) % 360.0 - 180.0


def public_graph(graph):
    return dict(nodes=[{key: node[key] for key in ("id", "xy")} for node in graph["nodes"]], edges=graph["edges"])


def graph_info(layout, graph_path):
    graph = read_json(graph_path)
    if public_graph(graph) != public_graph(layout["route_graph"]):
        raise ValueError("Supplied route graph nodes/edges differ from captured map.json")
    snap = float(graph["config"]["max_snap_distance"])
    cell = float(graph["cell_width_new_map_units"])
    if not all(math.isfinite(x) and x > 0 for x in (snap, cell)):
        raise ValueError("Invalid route graph distance configuration")
    return dict(artifact=artifact(graph_path), captured_graph_nodes_edges_match=True,
                max_snap_distance_map_units=snap, position_step_threshold_map_units=2*snap,
                cell_width_map_units=cell, position_step_threshold_cells=2*snap/cell,
                unit="arbitrary map units, not meters",
                rule="diagnostic candidate if consecutive available position displacement > 2 * max_snap_distance")


def locate_video(source, requested_roots):
    # Resolve the selected source without loading a model or decoding a frame.
    candidates = [directory / source for directory in requested_roots]
    fixed = ROOT.parent.parent / "Fixed-Route Navigation/Fixed-Route Navigation v1/videos"
    candidates += [ROOT / "videos" / source, fixed / source]
    for parent in (ROOT, *ROOT.parents):
        candidates.extend((parent / source, parent / "map_sources" / source))
    for path in candidates:
        if path.is_file():
            return path.resolve()
    raise FileNotFoundError(f"Cannot locate source {source}; pass --video-root")


def classify_intervals(rows, duration, support_cap):
    intervals = []
    if float(rows[0]["time"]) > 0:
        intervals.append((0.0, float(rows[0]["time"]), "unknown"))
    for index, row in enumerate(rows):
        start = float(row["time"])
        end = float(rows[index+1]["time"]) if index+1 < len(rows) else duration
        supported_end = start if row.get("status") == "dropped" else min(end, start + support_cap)
        if supported_end > start:
            intervals.append((start, supported_end, availability.classify(row)))
        if supported_end < end:
            intervals.append((supported_end, end, "unknown"))
    return intervals


def event_mode(event):
    mode = (event.get("navigation_display") or {}).get("mode", "missing")
    return mode if mode in MODES else "missing"


def arrow_payload(event):
    display = event.get("navigation_display") or {}
    guide = display.get("guide") or {}
    return (display.get("mode") in MODES[:3] and guide.get("state") == "guiding"
            and (finite(guide.get("display_turn_deg")) or finite(guide.get("turn_deg"))))


def event_episodes(poses, duration, key):
    """Observed event-state episodes; bounded by the next received pose's PTS.

    These describe server display messages, never interpolate measured poses.
    observed_span_s is conservative; duration_to_next_update_s includes the
    interval after the final observation until a different event or source EOF.
    """
    episodes = []
    for index, event in enumerate(poses):
        value = key(event)
        end = float(poses[index+1]["time"]) if index+1 < len(poses) else duration
        receipt = (event.get("probe_receipt") or {}).get("elapsed_s")
        age = (event.get("navigation_display") or {}).get("age_s")
        if not episodes or episodes[-1]["state"] != value:
            episodes.append(dict(state=value, first_frame=event["frame"], last_frame=event["frame"],
                                 start_s=float(event["time"]), last_observed_s=float(event["time"]),
                                 end_s=end, events=0, first_receipt_elapsed_s=receipt,
                                 last_receipt_elapsed_s=receipt, max_age_s=None))
        episode = episodes[-1]
        episode.update(last_frame=event["frame"], last_observed_s=float(event["time"]), end_s=end,
                       events=episode["events"]+1, last_receipt_elapsed_s=receipt)
        if finite(age):
            episode["max_age_s"] = max(age, episode["max_age_s"] or 0.0)
    for episode in episodes:
        episode["observed_span_s"] = episode["last_observed_s"] - episode["start_s"]
        episode["duration_to_next_update_s"] = episode["end_s"] - episode["start_s"]
        episode["receipt_observed_span_s"] = (
            episode["last_receipt_elapsed_s"] - episode["first_receipt_elapsed_s"]
            if all(finite(episode[k]) for k in ("last_receipt_elapsed_s", "first_receipt_elapsed_s")) else None)
    return episodes


def navigation(poses, duration, layout):
    counts = Counter(event_mode(event) for event in poses)
    states = Counter((event.get("guide") or {}).get("state", "missing") for event in poses)
    arrows = [event for event in poses if arrow_payload(event) and layout.get("geometry_status") != "failed"]
    episodes = event_episodes(poses, duration, event_mode)
    held = [episode for episode in episodes if episode["state"] == "held"]
    held_ages = [(event.get("navigation_display") or {}).get("age_s") for event in poses if event_mode(event) == "held"]
    held_ages = [age for age in held_ages if finite(age)]
    return dict(
        received_pose_events=len(poses), mode_counts={mode: counts[mode] for mode in MODES},
        mode_percent={mode: pct(counts[mode], len(poses)) for mode in MODES},
        strict_guide_state_counts=dict(states), strict_guiding_events=states["guiding"],
        strict_guiding_percent=pct(states["guiding"], len(poses)),
        display_arrow_payload_events=len(arrows), display_arrow_payload_percent=pct(len(arrows), len(poses)),
        display_arrow_by_mode=dict(Counter(event_mode(event) for event in arrows)),
        held_max_age_s=max(held_ages, default=None), held_episode_count=len(held),
        held_longest_observed_span=max(held, key=lambda episode: episode["observed_span_s"], default=None),
        held_longest_to_next_update=max(held, key=lambda episode: episode["duration_to_next_update_s"], default=None),
        denominator="received pose events, including invalid pose events; excludes coalesced and tracker-dropped frames",
        display_scope="Arrow-ready navigation_display.guide payload (guiding + finite turn); not browser rendering or route-gate simulation.",
        held_interval_scope="Consecutive received held events; observed span ends at last held event. End-bound duration extends to next different mode or source EOF.",
        accuracy_measured=False), dict(mode_episodes=episodes,
            strict_guide_episodes=event_episodes(poses, duration, lambda event: (event.get("guide") or {}).get("state", "missing")),
            arrow_payload_episodes=event_episodes(poses, duration, lambda event: bool(arrow_payload(event) and layout.get("geometry_status") != "failed")))


def discontinuities(rows, layout, graph):
    good = [row for row in rows if availability.classify(row) == "position_and_heading"]
    threshold = graph["position_step_threshold_map_units"]
    cell = graph["cell_width_map_units"]
    steps, jumps = [], []
    for previous, current in zip(good, good[1:]):
        distance = math.dist(position_xy(previous, layout), position_xy(current, layout))
        dt = float(current["time"]) - float(previous["time"])
        record = dict(from_frame=int(previous["frame"]), to_frame=int(current["frame"]),
                      start_s=float(previous["time"]), end_s=float(current["time"]), dt_s=dt,
                      frame_gap=int(current["frame"])-int(previous["frame"]),
                      distance_map_units=distance, distance_cells=distance/cell)
        steps.append(record)
        if distance > threshold + 1e-12:
            jumps.append(record)
    headings = [(row, yaw(row, layout)) for row in good]
    headings = [(row, angle) for row, angle in headings if angle is not None]
    turns = []
    for (previous, a), (current, b) in zip(headings, headings[1:]):
        dt = float(current["time"]) - float(previous["time"])
        delta = wrapped(b-a)
        if dt <= .1 + 1e-9 and abs(delta) > 45:
            turns.append(dict(from_frame=int(previous["frame"]), to_frame=int(current["frame"]),
                              start_s=float(previous["time"]), end_s=float(current["time"]), dt_s=dt,
                              frame_gap=int(current["frame"])-int(previous["frame"]),
                              from_kind=availability.classify(previous), to_kind=availability.classify(current),
                              from_yaw_deg=a, to_yaw_deg=b, wrapped_yaw_change_deg=delta))
    return dict(position_pairs=len(steps), position_step_map_units=availability.distribution([x["distance_map_units"] for x in steps]),
                position_jump_candidates=len(jumps), position_jump_candidates_dt_le_0_1s=sum(x["dt_s"] <= .1+1e-9 for x in jumps),
                position_jump_candidates_dt_gt_0_1s=sum(x["dt_s"] > .1+1e-9 for x in jumps),
                largest_position_step=max(steps, key=lambda x: x["distance_map_units"], default=None),
                yaw_candidates=len(turns), yaw_rule="Adjacent valid position+heading rows with usable horizontal heading, abs(wrapped yaw change) > 45 degrees and dt <= 0.1 seconds.",
                position_rule="Consecutive available horizontal positions; threshold = 2*max_snap_distance. Gaps retain dt/frame_gap and may include real motion.",
                interpretation="Candidates for inspection, including possible real turnarounds/relocalizations; no error label or meter-accuracy claim."), dict(position_jump_candidates=jumps, yaw_change_candidates=turns)


def analyze_run(run, graph_path, video_roots):
    probe = read_json(run / "summary.json")
    if probe.get("status") != "ok" or probe.get("video_limit_s", 0) != 0:
        raise ValueError("Probe is failed, incomplete, or source-limited")
    layout = read_json(run / "map.json")
    source = probe.get("source") or (probe.get("selected_video") or {}).get("name")
    video_path = locate_video(source, video_roots)
    metadata = availability.video_metadata(video_path)
    if (probe.get("video_frames") != metadata["frames"]
            or not math.isclose(probe["video_duration_s"], metadata["duration_s"], abs_tol=1e-7)
            or layout.get("video_frames") != metadata["frames"]
            or not math.isclose(layout["video_duration_s"], metadata["duration_s"], abs_tol=1e-7)):
        raise ValueError("Video header, probe and captured map metadata disagree")
    csv_path = run / "server_run/results.csv"
    with csv_path.open(encoding="utf-8-sig", newline="") as stream:
        rows = list(csv.DictReader(stream))
    tracker = read_json(run / "server_run/results.json")
    events = [json.loads(line) for line in (run / "received_events.jsonl").read_text(encoding="utf-8-sig").splitlines() if line.strip()]
    if tracker.get("source") != source:
        raise ValueError("Tracker source and probe source disagree")
    report = availability.summarize_rows(rows, duration_s=metadata["duration_s"], input_frames=metadata["frames"],
                                          tracker_summary=tracker, events=events,
                                          nominal_fps=metadata["nominal_average_fps"])
    if report["http_receipt"]["source"] != source:
        raise ValueError("Received stream source and probe source disagree")
    graph = graph_info(layout, graph_path)
    first = report["first_position_source_s"]
    gaps_after_first = ([interval for interval in report["no_position_intervals"]
                         if interval["start_s"] > first + 1e-9] if first is not None else [])
    source_intervals = classify_intervals(rows, metadata["duration_s"], report["sampling"]["support_cap_s"])
    nav, nav_intervals = navigation([event for event in events if event.get("event") == "pose"], metadata["duration_s"], layout)
    jumps, jump_intervals = discontinuities(rows, layout, graph)
    wall = report["tracker_wall_s"]
    receipt_wall = report["http_receipt"]["start_to_eof_receipt_wall_s"]
    compact = dict(run=run.name, source=source, status="complete", video_metadata=metadata,
                   source_video_path=str(video_path), source_identity_scope="Source name and header metadata checked; query content hash not recorded by original probe.",
                   frame_counts=report["frame_counts"], frame_percent=report["frame_percent"],
                   source_pts_seconds=report["coverage_seconds"], source_pts_percent=report["coverage_percent"],
                   sampling={key: value for key, value in report["sampling"].items() if key != "unobserved_intervals"},
                   first_position_source_s=first, first_position_available_source_clock_s=report["first_position_available_source_clock_s"],
                   longest_no_position_including_start=report["longest_no_position"],
                   longest_no_position_after_first_position=max(gaps_after_first, key=lambda x: x["duration_s"], default=None),
                   dropped_frames=report["frame_counts"]["dropped"], dropped_frame_percent=pct(report["frame_counts"]["dropped"], metadata["frames"]),
                   tracker_wall_s=wall, source_seconds_per_tracker_wall_second=metadata["duration_s"]/wall,
                   receipt_wall_s=receipt_wall, source_seconds_per_receipt_wall_second=metadata["duration_s"]/receipt_wall if receipt_wall else None,
                   rates_hz=report["rates_hz"], tracker_latency_ms=report["latency_ms"],
                   http_receipt=report["http_receipt"], navigation=nav, discontinuity_diagnostics=jumps,
                   map_diagnostics=graph, geometry_status=layout.get("geometry_status"),
                   raw_artifacts={name: artifact(run / name) for name in
                                  ("summary.json", "map.json", "received_events.jsonl", "server_run/results.csv", "server_run/results.json")})
    details = dict(run=run.name, source=source,
                   interval_convention=report["interval_convention"],
                   no_position=report["no_position_intervals"], no_position_after_first=gaps_after_first,
                   unknown=availability.intervals_where(source_intervals, ("unknown",)),
                   heading_only=availability.intervals_where(source_intervals, ("heading_only",)),
                   position_and_heading=availability.intervals_where(source_intervals, ("position_and_heading",)),
                   unobserved=report["sampling"]["unobserved_intervals"], blocks_10s=report["blocks_10s"],
                   **nav_intervals, **jump_intervals)
    return compact, details, rows, layout


def compare_repeats(a, b):
    summary_a, _, rows_a, map_a = a
    summary_b, _, rows_b, map_b = b
    if summary_a["source"] != summary_b["source"] or len(rows_a) != len(rows_b):
        raise ValueError("Repeat runs do not describe the same source/frame count")
    for key in ("basis", "origin", "route_graph"):
        if map_a[key] != map_b[key]:
            raise ValueError("Repeat runs use different captured map coordinate systems")
    cell = summary_a["map_diagnostics"]["cell_width_map_units"]
    threshold = summary_a["map_diagnostics"]["position_step_threshold_map_units"]
    counts, differences = Counter(), []
    for row_a, row_b in zip(rows_a, rows_b):
        if row_a["frame"] != row_b["frame"] or not math.isclose(float(row_a["time"]), float(row_b["time"]), abs_tol=1e-8):
            raise ValueError("Repeat source frame/PTS mismatch")
        kind_a, kind_b = availability.classify(row_a), availability.classify(row_b)
        counts[f"{kind_a}|{kind_b}"] += 1
        if kind_a == kind_b == "position_and_heading":
            horizontal = math.dist(position_xy(row_a, map_a), position_xy(row_b, map_b))
            distance = math.dist([float(row_a['c'+axis]) for axis in 'xyz'], [float(row_b['c'+axis]) for axis in 'xyz'])
            yaw_a, yaw_b = yaw(row_a, map_a), yaw(row_b, map_b)
            differences.append(dict(frame=int(row_a["frame"]), time_s=float(row_a["time"]),
                                    horizontal_distance_map_units=horizontal, horizontal_distance_cells=horizontal/cell,
                                    distance_3d_map_units=distance,
                                    absolute_wrapped_yaw_difference_deg=abs(wrapped(yaw_b-yaw_a)) if yaw_a is not None and yaw_b is not None else None))
    return dict(runs=[summary_a["run"], summary_b["run"]], source=summary_a["source"],
                source_frames=len(rows_a), classification_pair_counts=dict(counts), both_position_frames=len(differences),
                horizontal_distance_map_units=availability.distribution([x["horizontal_distance_map_units"] for x in differences]),
                horizontal_distance_cells=availability.distribution([x["horizontal_distance_cells"] for x in differences]),
                distance_3d_map_units=availability.distribution([x["distance_3d_map_units"] for x in differences]),
                absolute_wrapped_yaw_difference_deg=availability.distribution([x["absolute_wrapped_yaw_difference_deg"] for x in differences if x["absolute_wrapped_yaw_difference_deg"] is not None]),
                above_position_step_diagnostic_threshold=sum(x["horizontal_distance_map_units"] > threshold+1e-12 for x in differences),
                largest_horizontal_difference=max(differences, key=lambda x: x["horizontal_distance_map_units"], default=None),
                interpretation="Same-frame run-to-run repeatability in arbitrary map/cell units; no ground truth and no accuracy claim."), differences


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("runs_dir", nargs="?", type=Path, default=Path(__file__).resolve().parent)
    parser.add_argument("--run-dir", action="append", type=Path, help="Explicit run(s), e.g. old artifacts for isolated smoke validation")
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--route-graph", type=Path, default=ROOT / "map/all_recordings_16_holdout_video7_roads15_20261204/route_graph.json")
    parser.add_argument("--video-root", action="append", type=Path, default=[])
    args = parser.parse_args()
    output = args.output_dir or args.runs_dir
    if args.run_dir and not args.output_dir:
        parser.error("--run-dir requires --output-dir to keep smoke/explicit analyses isolated")
    runs = args.run_dir or [args.runs_dir / name for name in DEFAULT_RUNS]
    completed, skipped, cached = {}, {}, {}
    for run in runs:
        required = ("summary.json", "map.json", "received_events.jsonl", "server_run/results.csv", "server_run/results.json")
        missing = [name for name in required if not (run / name).is_file()]
        if missing:
            skipped[run.name] = dict(status="pending_or_incomplete", missing=missing)
            continue
        try:
            result = analyze_run(run, args.route_graph, args.video_root)
            summary, details, _, _ = result
            detail_path = output / "intervals" / (run.name + ".json")
            save(detail_path, details)
            summary["intervals_artifact"] = artifact(detail_path)
            completed[run.name], cached[run.name] = summary, result
        except (OSError, ValueError, TypeError, KeyError) as error:
            skipped[run.name] = dict(status="not_analyzed", reason=f"{type(error).__name__}: {error}")
    repeats = None
    if all(name in cached for name in ("video7_a", "video7_b")):
        repeats, rows = compare_repeats(cached["video7_a"], cached["video7_b"])
        repeat_path = output / "intervals/video7_repeat_frames.json"
        save(repeat_path, rows)
        repeats["per_frame_artifact"] = artifact(repeat_path)
    report = dict(generated_utc=datetime.now(timezone.utc).isoformat(),
                  status="complete" if not skipped else "partial",
                  scope="Stability and availability of captured live replay; no ground truth, no geometric/navigation accuracy, no browser rendering measurement.",
                  source_pts_policy="Dropped frames and time beyond min(100ms, 1.5 nominal frame periods) support are unknown; never carry a measured pose across gaps.",
                  navigation_policy="Confirmed, continued, held and unavailable are separate received-event display modes. Strict guiding and arrow-ready payload ratios have the same received-pose denominator.",
                  evaluator=artifact(Path(__file__)), shared_availability_evaluator=artifact(Path(availability.__file__)),
                  runs=completed, pending_or_failed=skipped, video7_repeatability=repeats)
    save(output / "summary.json", report)
    print(json.dumps(dict(output=str((output / "summary.json").resolve()), status=report["status"],
                          completed=list(completed), pending_or_failed=skipped,
                          video7_repeatability_available=repeats is not None), ensure_ascii=False, indent=2))
    return 0 if completed or all(x["status"] == "pending_or_incomplete" for x in skipped.values()) else 1


if __name__ == "__main__":
    raise SystemExit(main())
