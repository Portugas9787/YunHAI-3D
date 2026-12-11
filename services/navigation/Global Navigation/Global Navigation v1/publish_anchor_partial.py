"""Publish explicit partial coverage by quarantining failed poses, without a solve."""
import argparse
import csv
import hashlib
import json
from pathlib import Path
import shutil
import sqlite3
import sys

ROOT = Path(__file__).resolve().parent
WORKSPACE = ROOT.parents[4]
RAW = ROOT / ".cache/anchor_route_sample1/reconstruction"
STAGE = ROOT / ".cache/anchor_route1_partial/reconstruction"
OUTPUT = ROOT / "map/anchor_route1_partial"
sys.path.insert(0, str(ROOT / "app"))

import cv2
import numpy as np
import pycolmap as pc
from builder import multi_geometry as geometry
from builder.reference_geometry import save_json
from builder.trajectory_quality import trajectory_diagnostics, require_continuous_trajectory

QUARANTINES = [
    dict(start_s=54.63,end_s=71.10,reason="Unanchored branch and 54.86 s camera-position discontinuity; no useful route2 overlap"),
    dict(start_s=96.30,end_s=104.0,reason="Independent audit found an additional 97.03 s camera-position discontinuity"),
    dict(start_s=146.65,end_s=185.30,reason="147/158/181 s discontinuities and weak right-corridor geometry; this new branch is not accepted")]


def read_rows(path):
    with path.open(encoding="utf-8-sig",newline="") as stream:
        return list(csv.DictReader(stream))


def write_rows(path, records):
    with path.open("w",encoding="utf-8",newline="") as stream:
        writer=csv.DictWriter(stream,fieldnames=list(records[0]))
        writer.writeheader()
        writer.writerows(records)


def prepare():
    STAGE.mkdir(parents=True,exist_ok=True)
    if (STAGE / "curation_audit.json").exists():
        return
    raw=pc.Reconstruction(RAW / "sparse/0")
    rec=pc.Reconstruction(RAW / "sparse/0")
    records=read_rows(RAW / "frames.csv")
    source_order=["route_sample1.mp4"]+list(dict.fromkeys(r["source"] for r in records if r["source"]!="route_sample1.mp4"))
    for row in records:
        row["source_id"]=source_order.index(row["source"])
    records.sort(key=lambda r:(int(r["source_id"]),float(r["time"])))
    selected=[]
    per_interval=[]
    for interval in QUARANTINES:
        names=[r["name"] for r in records if r["source"]=="route_sample1.mp4"
               and interval["start_s"]<=float(r["time"])<=interval["end_s"]]
        registered=[]
        for name in names:
            image=rec.find_image_with_name(name)
            if image is not None and image.has_pose:
                rec.deregister_frame(image.frame_id)
                registered.append(name)
        selected.extend(registered)
        per_interval.append(dict(interval,sampled_views=len(names),excluded_registered_views=len(registered),names=names))
    pruned=0
    for point_id in list(rec.points3D):
        if rec.point3D(point_id).track.length()<2:
            rec.delete_point3D(point_id)
            pruned+=1
    if not rec.is_valid():
        raise ValueError("Curated reconstruction is invalid")
    remaining=[im for im in rec.images.values() if im.has_pose]
    max_change=max(float(np.abs(im.cam_from_world().matrix()-raw.image(im.image_id).cam_from_world().matrix()).max()) for im in remaining)
    if max_change>1e-10:
        raise ValueError("Curation unexpectedly moved an accepted camera")
    if sum(not im.name.startswith("s000_") for im in remaining)!=3141:
        raise ValueError("Curation must retain every accepted old camera")
    model=STAGE / "sparse/0"
    model.mkdir(parents=True,exist_ok=True)
    rec.write(model)
    shutil.copy2(RAW / "sparse/0/vertical.json",model / "vertical.json")
    write_rows(STAGE / "frames.csv",records)
    write_rows(STAGE / "sources.csv",records)
    (STAGE / "images").mkdir(exist_ok=True)
    for row in records:
        target=STAGE / "images" / row["name"]
        if not target.exists():
            shutil.copy2(RAW / "images" / row["name"],target)
    if not (STAGE / "database.db").exists():
        with sqlite3.connect((RAW / "database.db").as_uri()+"?mode=ro",uri=True) as src:
            with sqlite3.connect(STAGE / "database.db") as dest:
                src.backup(dest)
    tuples=[(r["name"],int(r["frame"]),float(r["time"]),r["source"],int(r["source_id"])) for r in records]
    quality=trajectory_diagnostics(rec,tuples)
    save_json(STAGE / "trajectory_quality.json",quality)
    by_name={im.name:im for im in remaining}
    primary=[r for r in records if r["source"]=="route_sample1.mp4"]
    covered=[float(r["time"]) for r in primary if r["name"] in by_name]
    gap,accepted=geometry._check_primary_gaps([float(r["time"]) for r in primary],covered,
                                             [(q["start_s"],q["end_s"]) for q in QUARANTINES])
    audit=dict(partial_coverage=True,raw_failed_stage=str(RAW),quarantines=per_interval,
               original_registered=raw.num_reg_images(),registered=rec.num_reg_images(),
               excluded_new_views=len(selected),remaining_new_views=len(covered),sampled_new_views=len(primary),
               remaining_old_views=3141,landmarks=rec.num_points3D(),explicit_short_track_prunes=pruned,
               mean_reprojection_px=rec.compute_mean_reprojection_error(),
               maximum_remaining_camera_matrix_change=max_change,maximum_primary_gap_s=gap,
               accepted_primary_gaps=accepted,trajectory_quality=quality,
               source2_held_out=True,video7_is_training=True,
               warning="Only the retained walked network is accepted; quarantined areas and unobserved free space are not covered")
    save_json(STAGE / "curation_audit.json",audit)
    print(json.dumps({k:v for k,v in audit.items() if k not in ("quarantines","trajectory_quality")},indent=2),flush=True)
    require_continuous_trajectory(quality)


def freeze():
    audit=json.loads((STAGE / "curation_audit.json").read_text(encoding="utf-8"))
    require_continuous_trajectory(audit["trajectory_quality"])
    if (STAGE / "frozen.json").exists():
        return
    base=WORKSPACE / "maps/all_recordings_tv_pillar_v7"
    base_manifest=json.loads((base / "frozen.json").read_text(encoding="utf-8"))
    training={entry["file"]:entry for entry in base_manifest["training_sources"]}
    records=read_rows(STAGE / "frames.csv")
    order=list(dict.fromkeys(r["source"] for r in records))
    sources=[ROOT / "videos/route_sample1.mp4"]+[WORKSPACE / training[name]["relative_path"] for name in order[1:]]
    hashes=geometry._source_hashes(sources[:1])+[training[name]["sha256"] for name in order[1:]]
    tuples=[(r["name"],int(r["frame"]),float(r["time"]),r["source"],int(r["source_id"])) for r in records]
    rec=pc.Reconstruction(STAGE / "sparse/0")
    with sqlite3.connect(STAGE / "database.db") as db:
        verified=db.execute("SELECT COUNT(*) FROM two_view_geometries WHERE rows>=15").fetchone()[0]
    info=geometry._finish(rec,sources,tuples,STAGE,0,verified,hashes=hashes,trajectory_check=True,
                          declared_primary_gaps=[(q["start_s"],q["end_s"]) for q in QUARANTINES])
    anchor=json.loads((RAW / "anchor_provenance.json").read_text(encoding="utf-8"))
    quarantine_manifest=[dict(source="route_sample1.mp4",**{key:row[key] for key in
                         ("start_s","end_s","reason","sampled_views","excluded_registered_views")})
                         for row in audit["quarantines"]]
    info.update(partial_coverage=True,coverage_warning=audit["warning"],quarantined_intervals=quarantine_manifest,
                curation_audit=audit,anchor_provenance=anchor,independent_validation_sources=["route_sample2.mp4"],
                video7_is_training=True,excluded_training_sources=[dict(file="map_pillar.mp4",used_views=0,
                    sampled=291,reason=anchor["exclusion_reason"])])
    # Retain the established old-world vertical as well as all accepted poses.
    original_vertical=json.loads((RAW / "sparse/0/vertical.json").read_text(encoding="utf-8"))
    save_json(STAGE / "sparse/0/vertical.json",original_vertical)
    info["scene_vertical"]=original_vertical
    save_json(STAGE / "frozen.json",info)
    print("[partial] Frozen explicit partial coverage; excluded samples remain in frames.csv",flush=True)


def assets():
    from builder.assets import build_assets
    build_assets(STAGE,OUTPUT)
    print(f"[partial] Runtime assets ready: {OUTPUT}",flush=True)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--through",choices=("model","freeze","assets"),default="model")
    args=parser.parse_args()
    cv2.setNumThreads(1)
    pc.logging.minloglevel=int(pc.logging.WARNING)
    prepare()
    if args.through=="model":
        return
    freeze()
    if args.through=="assets":
        assets()


if __name__=="__main__":
    main()
