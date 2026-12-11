"""Offline re-evaluation of the same captured poses, not a new RGB/timing test.

Example:
  python experiments/audit_entry_association.py results/reuse_fixed/live-route2-latest/received_events.jsonl --map map/anchor_route1_partial --seconds 10 --output results/entry-association.json

Accepts received SSE JSONL or tracker poses.jsonl. Recorded guide fields, when
present, are the baseline; missing baseline fields are never reconstructed.
No frames, positions, timestamps or skipped updates are synthesized.
"""
import argparse
from collections import Counter
import hashlib
import json
import math
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "app"))
from phone_pair_tools.global_guidance import GlobalGuidance
from phone_pair_tools.map_store import read_map


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def positive(value):
    result = float(value)
    if not math.isfinite(result) or result <= 0:
        raise argparse.ArgumentTypeError("seconds must be positive and finite")
    return result


def captured_poses(path, seconds):
    source, poses, previous, starts = None, [], None, 0
    with path.open(encoding="utf-8-sig") as stream:
        for line in stream:
            if not line.strip():
                continue
            row = json.loads(line)
            if row.get("event") == "start":
                starts += 1
                if starts > 1:
                    raise ValueError("Provide one captured run, not concatenated replays")
                source = row.get("source")
            if row.get("event") != "pose":
                continue
            stamp = float(row["time"])
            if not math.isfinite(stamp) or stamp < 0 or (previous is not None and stamp < previous):
                raise ValueError("Captured source timestamps must be finite and nondecreasing")
            previous = stamp
            if stamp < seconds:
                poses.append(row)
    if not poses:
        raise ValueError("No captured poses in the requested source-time window")
    return source, poses


def state_summary(events, prefix):
    measured = [row for row in events if row[prefix + "_state"] is not None]
    first = {}
    for row in measured:
        first.setdefault(row[prefix + "_state"], row["time_s"])
    return dict(recorded_events=len(measured), missing_events=len(events) - len(measured),
                state_counts=dict(Counter(row[prefix + "_state"] for row in measured)),
                instruction_counts=dict(Counter(row[prefix + "_instruction"] or "none" for row in measured)),
                first_state_time_s=first)


def evaluate(poses, layout, graph):
    basis, origin = np.asarray(layout["basis"], float), np.asarray(layout["origin"], float)
    if basis.shape != (2, 3) or origin.shape != (3,) or not np.isfinite(basis).all() or not np.isfinite(origin).all():
        raise ValueError("Map projection requires a finite 2x3 basis and 3D origin")
    guide, events = GlobalGuidance(graph), []
    for row in poses:
        valid = bool(int(row["valid"]))
        xy = forward = None
        if valid:
            xyz = np.array([row[k] for k in ("cx", "cy", "cz")], float)
            facing = np.array([row[k] for k in ("fx", "fy", "fz")], float)
            if not np.isfinite(xyz).all() or not np.isfinite(facing).all():
                raise ValueError("A valid recorded pose contains nonfinite measurements")
            xy, forward = basis @ (xyz - origin), basis @ facing
        elif "heading_only_fx" in row:
            facing = np.array([row[k] for k in ("heading_only_fx", "heading_only_fy", "heading_only_fz")], float)
            if not np.isfinite(facing).all():
                raise ValueError("Recorded heading contains nonfinite measurements")
            forward = basis @ facing
        heading_only = xy is None and forward is not None
        current = guide.update(row["time"], xy, forward, heading_only=heading_only)
        baseline = row.get("guide") or {}
        events.append(dict(time_s=float(row["time"]), frame=row.get("frame"), valid=valid,
                           heading_only=heading_only, baseline_state=baseline.get("state"),
                           baseline_instruction=baseline.get("instruction"),
                           baseline_plan_reason=(row.get("planned_route") or {}).get("reason"),
                           reevaluated_state=current["state"], reevaluated_instruction=current.get("instruction"),
                           reevaluated_plan_reason=guide.plan.get("reason") if xy is not None and guide.plan else None))
    return events


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("poses", type=Path, help="Captured received_events.jsonl or tracker poses.jsonl")
    parser.add_argument("--map", type=Path, help="Runtime map directory; omitted uses current.json")
    parser.add_argument("--seconds", type=positive, default=10., help="Analyze 0 <= source time < seconds (default 10)")
    parser.add_argument("--output", type=Path, help="New JSON report, including every evaluated event; never overwrite")
    args = parser.parse_args()
    reference = read_map(args.map)
    directory = reference.directory
    graph_file = directory / "route_graph.json"
    graph = json.loads(graph_file.read_bytes())
    for filename, field in (("coordinates.json", "map_coordinates_sha256"), ("frozen.json", "map_frozen_sha256")):
        if graph.get(field) != digest(directory / filename):
            raise ValueError(f"Graph checksum does not match {filename}")
    layout = json.loads(reference.coordinates.read_bytes())
    source, poses = captured_poses(args.poses, args.seconds)
    events = evaluate(poses, layout, graph)
    code = ROOT / "app/phone_pair_tools"
    baseline = state_summary(events, "baseline")
    reevaluated = state_summary(events, "reevaluated")
    summary = dict(measurement="offline re-evaluation of the same captured measured poses in recorded order",
                   limitations="No new RGB localization, no interpolation, no ground truth, no real-time or HTTP latency measurement; "
                               "counts describe captured pose events, not all source frames or navigation accuracy.",
                   baseline_source="original recorded SSE guide fields only; absent fields remain missing",
                   source=source, input_file=str(args.poses.resolve()), input_sha256=digest(args.poses),
                   map_directory=str(directory), map_graph_sha256=digest(graph_file),
                   code_sha256={name: digest(code / name) for name in ("global_graph.py", "global_guidance.py", "route_guidance.py")},
                   source_window_s=[0., args.seconds], first_event_s=events[0]["time_s"], last_event_s=events[-1]["time_s"],
                   captured_pose_events=len(events), valid_pose_events=sum(r["valid"] for r in events),
                   heading_only_pose_events=sum(r["heading_only"] for r in events), baseline=baseline, reevaluated=reevaluated,
                   state_changed_events=sum(r["baseline_state"] is not None and r["baseline_state"] != r["reevaluated_state"] for r in events))
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        with args.output.open("x", encoding="utf-8") as output:
            json.dump(dict(summary=summary, events=events), output, ensure_ascii=False, indent=2, allow_nan=False)
    print(json.dumps(summary, ensure_ascii=False, indent=2, allow_nan=False), flush=True)


if __name__ == "__main__":
    main()
