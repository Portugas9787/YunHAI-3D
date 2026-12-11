"""Bounded third experiment: seek longer revisits for weak office turn segments."""
import csv
import json
from pathlib import Path
import shutil
import sqlite3
import sys
import time

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "app"))

import cv2
from builder import multi_geometry as geometry
from builder.reference_geometry import save_json
from builder.trajectory_quality import trajectory_diagnostics
from build_global_experiment import loop_diagnostics

BASE = ROOT / ".cache/route_sample1/reconstruction"
STAGE = ROOT / ".cache/route_sample1/loop-refinement"


def main():
    STAGE.mkdir(parents=True, exist_ok=True)
    cv2.setNumThreads(1)
    if not (STAGE / "database.db").exists():
        with sqlite3.connect(BASE / "database.db") as connection:
            if connection.execute("PRAGMA wal_checkpoint(TRUNCATE)").fetchone()[0]:
                raise RuntimeError("Baseline database has outstanding WAL writers")
        shutil.copy2(BASE / "database.db", STAGE / "database.db")
        shutil.copy2(BASE / "frames.csv", STAGE / "frames.csv")
    (STAGE / "images").mkdir(exist_ok=True)
    for image in (BASE / "images").iterdir():
        destination = STAGE / "images" / image.name
        if not destination.exists():
            shutil.copy2(image, destination)
    with (STAGE / "frames.csv").open(encoding="utf-8", newline="") as handle:
        records = [(r["name"], int(r["frame"]), float(r["time"]), r["source"], int(r["source_id"]))
                   for r in csv.DictReader(handle)]
    queries = [i for i, row in enumerate(records) if 95 <= row[2] <= 170][::2]
    if not (STAGE / "matching.complete").exists():
        pairfile = geometry._make_pairs(records, STAGE, query_indices=queries,
                                        same_source_candidates=12, sequential_steps=(),
                                        temporal_exclusion_s=25., candidate_time_separation_s=3.)
        candidates = pairfile.read_text(encoding="utf-8").splitlines()
        if len(candidates) > 2000:
            raise ValueError("Focused candidate budget exceeded")
        print(f"[third] {len(queries)} queries, {len(candidates)} candidate pairs across >=25 s", flush=True)
        geometry._match(STAGE, pairfile)
        (STAGE / "matching.complete").write_text("ok", encoding="ascii")
    print("[third] Starting GLOMAP with the preserved baseline plus additional verified loops", flush=True)
    rec, informative, pairs = geometry._solve(STAGE, resume=True)
    quality = trajectory_diagnostics(rec, records)
    save_json(STAGE / "trajectory_quality.json", quality)
    loop_diagnostics(STAGE, records, rec)
    print(json.dumps(quality, indent=2), flush=True)
    digest = json.loads((BASE / "frozen.json").read_bytes())["sha256"]
    geometry._finish(rec, [ROOT / "videos/route_sample1.mp4"], records, STAGE,
                     informative, pairs, hashes=[digest], trajectory_check=True)
    print("[third] Geometry passed continuity and coverage checks", flush=True)


if __name__ == "__main__":
    started = time.monotonic()
    try:
        main()
    finally:
        print(f"[third] Elapsed {time.monotonic()-started:.1f}s; all experiment stages preserved", flush=True)
