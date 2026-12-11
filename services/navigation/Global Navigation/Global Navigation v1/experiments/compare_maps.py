"""Compare maps by replaying the same RGB videos through one tracker snapshot."""

import argparse
import csv
import hashlib
from itertools import groupby
import json
from pathlib import Path
import shutil
import subprocess
import sys


ROOT = Path(__file__).resolve().parents[1]
APP = ROOT / "app"
sys.path.insert(0, str(APP))
from phone_pair_tools.map_store import read_map, resolve_video


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def report_pose_rows(path):
    with path.open(encoding="utf-8", newline="") as stream:
        rows = list(csv.DictReader(stream))
    good = sum(row["valid"] == "1" for row in rows)
    skipped = sum(row["status"] == "dropped" for row in rows)
    if not rows:
        raise ValueError("The tracker produced no source frames")
    longest = None
    for valid, group in groupby(rows, key=lambda row: row["valid"] == "1"):
        if not valid:
            frames = list(group)
            start, end = float(frames[0]["time"]), float(frames[-1]["time"])
            if longest is None or end-start > longest["span_s"]:
                longest = dict(start_s=start, end_s=end, span_s=end-start, frames=len(frames))
    return dict(source_frames=len(rows), valid_frames=good, valid_fraction=good/len(rows),
                skipped_frames=skipped, processed_without_position=len(rows)-good-skipped,
                heading_only_frames=sum(row["valid"] != "1" and bool(row["heading_only_fx"])
                                        for row in rows),
                longest_without_position=longest)


def run(tracker, assets, video, folder, limit):
    folder.mkdir(parents=True)
    output = folder / "raw_frames.csv"
    command = [sys.executable, "-X", "utf8", str(tracker), "--video", str(video),
               "--map", str(assets.directory), "--model", str(assets.model),
               "--bank", str(assets.bank), "--mode", assets.mode, "--out", str(output),
               *assets.extra_args]
    if limit:
        command.extend(("--limit", str(limit)))
    with (folder / "tracker.log").open("wb") as log:
        subprocess.run(command, cwd=ROOT, stdout=log, stderr=subprocess.STDOUT, check=True)
    result = report_pose_rows(output)
    measured = json.loads(output.with_suffix(".json").read_bytes())
    if (result["source_frames"], result["valid_frames"], result["skipped_frames"]) != (
            measured["frames"], measured["valid"], measured["dropped"]):
        raise ValueError("Raw pose rows disagree with the tracker summary")
    source_names = {name.casefold() for name in assets.reference.split(" + ")}
    return dict(video=video.name, map=assets.directory.name, video_sha256=digest(video),
                model_fingerprint=digest(assets.directory / "frozen.json"),
                tracker_sha256=digest(tracker), in_mapping_sources=video.name.casefold() in source_names,
                source_duration_s=measured["duration"], stream_wall_s=measured["stream_wall_s"],
                valid_latency_ms_percentiles=measured["valid_latency_ms_percentiles"], **result)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("videos", nargs="+", type=resolve_video, help="Video filenames or paths")
    parser.add_argument("--map", action="append", required=True, type=Path, help="Map directory, repeat to compare")
    parser.add_argument("--out", required=True, type=Path, help="New report directory")
    parser.add_argument("--limit", type=float, default=0., help="Optional smoke test length in seconds")
    args = parser.parse_args()
    maps = [read_map(p) for p in args.map]
    if len({a.directory.name for a in maps}) != len(maps) or len({v.stem for v in args.videos}) != len(args.videos):
        parser.error("Choose inputs with distinct names")
    if not 0 <= args.limit < float("inf"):
        parser.error("--limit must be a finite nonnegative value")
    args.out = args.out.resolve()
    args.out.mkdir(parents=True)
    snapshot = args.out / "snapshot" / "app"
    shutil.copytree(APP, snapshot, ignore=shutil.ignore_patterns("__pycache__"))
    tracker = snapshot / "tracker" / "online.py"
    reports = []
    for video in args.videos:
        for assets in maps:
            print(f"{video.name} · {assets.directory.name}", flush=True)
            report = run(tracker, assets, video, args.out / video.stem / assets.directory.name, args.limit)
            reports.append(report)
            pending = args.out / "benchmark.tmp"
            pending.write_text(json.dumps(reports, ensure_ascii=False, indent=2)+"\n", encoding="utf-8")
            pending.replace(args.out / "benchmark.json")
            print(f"{report['valid_frames']}/{report['source_frames']} valid "
                  f"({100*report['valid_fraction']:.2f}%), {report['skipped_frames']} skipped", flush=True)


if __name__ == "__main__":
    main()
