"""Jointly register both new mapping videos against an unchanged old-only anchor."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import csv
import hashlib
import json
from pathlib import Path
import shutil
import sqlite3
import sys
import time

ROOT=Path(__file__).resolve().parent
PRIOR=ROOT / ".cache/anchor_route_sample1/reconstruction"
MERGED=ROOT / ".cache/route_samples_merged/reconstruction"
STAGE=ROOT / ".cache/anchor_route_samples/reconstruction"
ANCHOR=STAGE / "anchor/sparse/0"
PAIR_BASE=2147483647
sys.path.insert(0,str(ROOT / "app"))
import cv2
import numpy as np
import pycolmap as pc
from builder import multi_geometry as geometry
from builder.reference_geometry import save_json
from builder.trajectory_quality import trajectory_diagnostics


def read_rows(path):
    with path.open(encoding="utf-8-sig",newline="") as handle:
        return list(csv.DictReader(handle))


def write_rows(path,rows):
    with path.open("w",encoding="utf-8",newline="") as handle:
        writer=csv.DictWriter(handle,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)


def prepare():
    STAGE.mkdir(parents=True,exist_ok=True)
    if (STAGE / "prepared.complete").exists():
        return
    print("[both] Copying prior feature/match database; no new-camera poses are imported",flush=True)
    if not (STAGE / "database.db").exists():
        with sqlite3.connect((PRIOR / "database.db").as_uri()+"?mode=ro",uri=True) as source:
            with sqlite3.connect(STAGE / "database.db") as dest:
                source.backup(dest)
    if not ANCHOR.exists():
        shutil.copytree(PRIOR / "anchor/sparse/0",ANCHOR)
    previous=read_rows(PRIOR / "frames.csv")
    second=[row for row in read_rows(MERGED / "frames.csv") if row["source"]=="route_sample2.mp4"]
    source_order=["route_sample1.mp4","route_sample2.mp4"]+list(dict.fromkeys(
        row["source"] for row in previous if row["source"]!="route_sample1.mp4"))
    records=previous+second
    for row in records:
        row["source_id"]=source_order.index(row["source"])
    records.sort(key=lambda row:(int(row["source_id"]),float(row["time"])))
    write_rows(STAGE / "frames.csv",records)
    write_rows(STAGE / "sources.csv",records)
    write_rows(STAGE / "new_sources.csv",[row for row in records if int(row["source_id"])<2])
    (STAGE / "images").mkdir(exist_ok=True)
    for row in records:
        source=MERGED if row["source"]=="route_sample2.mp4" else PRIOR
        target=STAGE / "images" / row["name"]
        if not target.exists():
            shutil.copy2(source / "images" / row["name"],target)
    identical=0;raw_imports=[]
    with sqlite3.connect((MERGED / "database.db").as_uri()+"?mode=ro",uri=True) as source:
        with sqlite3.connect(STAGE / "database.db") as dest:
            src_names=dict(source.execute("SELECT image_id,name FROM images"))
            dst_ids={name:i for i,name in dest.execute("SELECT image_id,name FROM images")}
            for image_id,name in src_names.items():
                if not name.startswith("s000_"):
                    continue
                for table,columns in (("keypoints","rows,cols,data"),("descriptors","type,rows,cols,data")):
                    left=source.execute(f"SELECT {columns} FROM {table} WHERE image_id=?",(image_id,)).fetchone()
                    right=dest.execute(f"SELECT {columns} FROM {table} WHERE image_id=?",(dst_ids[name],)).fetchone()
                    if left!=right:
                        raise ValueError(f"Cannot reuse match indices: {name} {table} differ")
                identical+=1
            maximum=dest.execute("SELECT MAX(image_id) FROM images").fetchone()[0]
            frame_max=dest.execute("SELECT MAX(frame_id) FROM frames").fetchone()[0]
            for offset,row in enumerate(second,1):
                if row["name"] in dst_ids:
                    continue
                sid=next(i for i,name in src_names.items() if name==row["name"])
                image_id=maximum+offset;frame_id=frame_max+offset
                dest.execute("INSERT INTO images VALUES(?,?,?)",(image_id,row["name"],1))
                dest.execute("INSERT INTO frames VALUES(?,?)",(frame_id,1))
                dest.execute("INSERT INTO frame_data VALUES(?,?,?,?)",(frame_id,image_id,1,0))
                kp=source.execute("SELECT rows,cols,data FROM keypoints WHERE image_id=?",(sid,)).fetchone()
                desc=source.execute("SELECT type,rows,cols,data FROM descriptors WHERE image_id=?",(sid,)).fetchone()
                dest.execute("INSERT INTO keypoints VALUES(?,?,?,?)",(image_id,*kp))
                dest.execute("INSERT INTO descriptors VALUES(?,?,?,?,?)",(image_id,*desc))
                dst_ids[row["name"]]=image_id
            for pair_id,n,cols,blob in source.execute("SELECT pair_id,rows,cols,data FROM matches"):
                a,b=pair_id//PAIR_BASE,pair_id%PAIR_BASE
                na,nb=src_names[a],src_names[b]
                if not (na.startswith("s001_") or nb.startswith("s001_")):
                    continue
                da,db=dst_ids[na],dst_ids[nb]
                if da>db:
                    da,db=db,da
                    if n:
                        blob=np.frombuffer(blob,dtype=np.uint32).reshape(-1,2)[:,::-1].copy().tobytes()
                dest.execute("INSERT OR IGNORE INTO matches VALUES(?,?,?,?)",(da*PAIR_BASE+db,n,cols,blob))
                raw_imports.append(dict(a=da,b=db,rows=n))
            if list(dest.execute("PRAGMA foreign_key_check")):
                raise ValueError("Imported rows violate database references")
    if identical!=504:
        raise ValueError(f"Unexpected source1 feature identity coverage: {identical}")
    anchor=pc.Reconstruction(ANCHOR)
    if anchor.num_reg_images()!=3141 or any(im.has_pose and (im.name.startswith("s000_") or im.name.startswith("s001_") or im.name.startswith("pl_")) for im in anchor.images.values()):
        raise ValueError("Input anchor must contain only the approved 3141 old cameras")
    new_sources=[ROOT / "videos/route_sample1.mp4",ROOT / "videos/route_sample2.mp4"]
    hashes=geometry._source_hashes(new_sources)
    report=dict(anchor=str(ANCHOR),anchor_registered=anchor.num_reg_images(),anchor_points=anchor.num_points3D(),
                reused_source1_database=str(PRIOR / "database.db"),source2_feature_database=str(MERGED / "database.db"),
                source1_identical_keypoint_and_descriptor_rows=identical,
                new_training_sources=[dict(file=path.name,sha256=sha,sampled=count) for path,sha,count in zip(new_sources,hashes,[504,288])],
                held_out_sources=[],video7_is_training=True,excluded_source="map_pillar.mp4",
                source2_image_id_range=[min(r["a"] for r in raw_imports if r["a"]>3985),max(r["b"] for r in raw_imports)],
                imported_raw_pair_count=len(raw_imports),positive_raw_pair_count=sum(r["rows"]>0 for r in raw_imports),
                intrinsics=next(iter(anchor.cameras.values())).params.tolist(),
                policy="Old cameras fixed; both new videos jointly optimized. Old calibrated E/R/t from merged reconstruction are not reused.")
    save_json(STAGE / "imported_raw_pairs.json",raw_imports)
    save_json(STAGE / "experiment.json",report)
    (STAGE / "prepared.complete").write_text("ready",encoding="ascii")
    print(json.dumps(report,indent=2),flush=True)


def verify_imported():
    if (STAGE / "verified_imports.complete").exists():
        return
    pairs=json.loads((STAGE / "imported_raw_pairs.json").read_text(encoding="utf-8"))
    with sqlite3.connect(STAGE / "database.db") as sql:
        existing={row[0] for row in sql.execute("SELECT pair_id FROM two_view_geometries")}
        pairs=[row for row in pairs if row["a"]*PAIR_BASE+row["b"] not in existing]
        involved={i for row in pairs for i in (row["a"],row["b"])}
        points={i:np.frombuffer(data,dtype=np.float32).reshape(n,cols)[:,:2].astype(np.float64)
                for i,n,cols,data in sql.execute("SELECT image_id,rows,cols,data FROM keypoints") if i in involved}
        raw={pid:np.frombuffer(data,dtype=np.uint32).reshape(n,cols).copy() if n else np.empty((0,2),np.uint32)
             for pid,n,cols,data in sql.execute("SELECT pair_id,rows,cols,data FROM matches")
             if pid//PAIR_BASE in involved and pid%PAIR_BASE in involved}
    with pc.Database.open(STAGE / "database.db") as db:
        camera=db.read_camera(1)
    print(f"[both] Re-verifying {len(pairs)} cached raw pairs at fixed K={camera.params[0]:.4f}",flush=True)
    def estimate(row):
        opts=pc.TwoViewGeometryOptions()
        opts.ransac.max_error=3.;opts.ransac.max_num_trials=1800;opts.ransac.random_seed=13;opts.ransac.num_threads=1
        matches=raw[row["a"]*PAIR_BASE+row["b"]]
        result=(pc.estimate_two_view_geometry(camera,points[row["a"]],camera,points[row["b"]],matches,opts)
                if len(matches)>=15 else pc.TwoViewGeometry())
        return row,result
    good=0;started=time.monotonic()
    with ThreadPoolExecutor(max_workers=6) as pool,pc.Database.open(STAGE / "database.db") as db:
        for count,(row,result) in enumerate(pool.map(estimate,pairs),1):
            db.write_two_view_geometry(row["a"],row["b"],result)
            good+=len(result.inlier_matches)>=15
            if count%400==0:
                print(f"[both] Verified {count}/{len(pairs)} raw pairs; {good} usable, {time.monotonic()-started:.0f}s",flush=True)
    (STAGE / "verified_imports.complete").write_text("ready",encoding="ascii")


def match_old():
    if (STAGE / "matching.complete").exists():
        return
    verify_imported()
    rec=pc.Reconstruction(ANCHOR)
    registered={im.name for im in rec.images.values() if im.has_pose}
    records=read_rows(STAGE / "frames.csv");old=[r for r in records if r["name"] in registered]
    sources=list(dict.fromkeys(r["source"] for r in old));selected=[];last={}
    for row in old:
        t=float(row["time"])
        if t-last.get(row["source"],-100.)<.4:
            continue
        last[row["source"]]=t
        selected.append((row["name"],int(row["frame"]),t+10000*sources.index(row["source"]),row["source"],1))
    old_count=len(selected)
    selected.extend((r["name"],int(r["frame"]),float(r["time"]),r["source"],0)
                    for r in records if r["source"]=="route_sample2.mp4")
    pairfile=geometry._make_pairs(selected,STAGE,query_indices=range(old_count,len(selected)),
                                 same_source_candidates=0,cross_source_candidates=6,ensure_cross_source=True,sequential_steps=())
    with sqlite3.connect(STAGE / "database.db") as db:
        ids={name:i for i,name in db.execute("SELECT image_id,name FROM images")}
        existing={row[0] for row in db.execute("SELECT pair_id FROM two_view_geometries")}
    pairs=[tuple(line.split()) for line in pairfile.read_text(encoding="utf-8").splitlines()]
    pending=[(a,b) for a,b in pairs if min(ids[a],ids[b])*PAIR_BASE+max(ids[a],ids[b]) not in existing]
    pairfile=STAGE / "source2_old_pending.txt"
    pairfile.write_text("".join(f"{a} {b}\n" for a,b in pending),encoding="utf-8")
    print(f"[both] Matching {len(pending)} source2-to-old candidate pairs",flush=True)
    if pending:
        geometry._match(STAGE,pairfile)
    (STAGE / "matching.complete").write_text(str(len(pairs)),encoding="ascii")


def solve():
    if (STAGE / "registration_audit.json").exists():
        return
    anchor=pc.Reconstruction(ANCHOR)
    old={im.image_id:im for im in anchor.images.values() if im.has_pose}
    records=read_rows(STAGE / "new_sources.csv")
    opts=pc.IncrementalPipelineOptions()
    opts.num_threads=opts.mapper.num_threads=6
    opts.random_seed=opts.mapper.random_seed=71
    opts.fix_existing_frames=opts.mapper.fix_existing_frames=True
    opts.multiple_models=False;opts.ba_use_gpu=False;opts.extract_colors=False
    opts.ba_refine_focal_length=opts.ba_refine_principal_point=opts.ba_refine_extra_params=False
    opts.mapper.abs_pose_refine_focal_length=opts.mapper.abs_pose_refine_extra_params=False
    opts.mapper.abs_pose_min_num_inliers=24;opts.mapper.abs_pose_max_error=5.
    opts.ba_local_max_num_iterations=25;opts.ba_local_max_refinements=1
    opts.ba_global_max_num_iterations=26;opts.ba_global_max_refinements=1
    opts.ba_global_frames_ratio=1.5;opts.ba_global_points_ratio=1.7
    opts.structure_less_registration_fallback=False
    opts.image_names={im.name for im in old.values()}|{r["name"] for r in records}
    output=STAGE / "incremental";output.mkdir(exist_ok=True)
    count=0;started=time.monotonic()
    def progress():
        nonlocal count
        count+=1
        if count%50==0:
            print(f"[both] Registered {count} new-view events in {time.monotonic()-started:.0f}s",flush=True)
    print("[both] Solving both new mapping videos with 3141 old cameras fixed",flush=True)
    models=pc.incremental_mapping(STAGE / "database.db",STAGE / "images",output,options=opts,input_path=ANCHOR,next_image_callback=progress)
    if not models:
        raise RuntimeError("No anchored joint model returned")
    rec=max(models.values(),key=lambda item:item.num_reg_images())
    final=STAGE / "sparse/0";final.mkdir(parents=True,exist_ok=True);rec.write(final)
    shutil.copy2(ANCHOR / "vertical.json",final / "vertical.json")
    delta=max(float(np.abs(im.cam_from_world().matrix()-rec.image(i).cam_from_world().matrix()).max()) for i,im in old.items())
    if delta>1e-7 or any(im.has_pose and im.name.startswith("pl_") for im in rec.images.values()):
        raise ValueError("Fixed-anchor or pillar exclusion invariant failed")
    tuples=[(r["name"],int(r["frame"]),float(r["time"]),r["source"],int(r["source_id"])) for r in records]
    quality=trajectory_diagnostics(rec,tuples)
    old_xyz={pid:point.xyz.copy() for pid,point in anchor.points3D.items()}
    shifts=[float(np.linalg.norm(rec.point3D(pid).xyz-xyz)) for pid,xyz in old_xyz.items() if pid in rec.points3D]
    training=[]
    for source in ("route_sample1.mp4","route_sample2.mp4"):
        sampled=[r for r in records if r["source"]==source]
        accepted=[r for r in sampled if (im:=rec.find_image_with_name(r["name"])) is not None and im.has_pose]
        training.append(dict(file=source,sampled=len(sampled),registered=len(accepted),first_s=float(accepted[0]["time"]) if accepted else None,last_s=float(accepted[-1]["time"]) if accepted else None))
    report=dict(registered=rec.num_reg_images(),old_registered=len(old),new_training_sources=training,held_out_sources=[],
                landmarks=rec.num_points3D(),mean_reprojection_px=rec.compute_mean_reprojection_error(),
                maximum_old_camera_matrix_change=delta,intrinsics=next(iter(rec.cameras.values())).params.tolist(),
                original_point_displacement_p50_p95_p99_max=np.percentile(shifts,[50,95,99,100]).tolist(),
                new_trajectory=quality,solve_elapsed_s=time.monotonic()-started,excluded_source="map_pillar.mp4",video7_is_training=True)
    save_json(STAGE / "registration_audit.json",report)
    save_json(STAGE / "trajectory_quality.json",quality)
    print(json.dumps(report,indent=2),flush=True)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--through",choices=("prepare","matching","solve"),default="prepare")
    args=parser.parse_args();cv2.setNumThreads(1);pc.logging.minloglevel=int(pc.logging.WARNING)
    prepare()
    if args.through=="prepare":return
    match_old()
    if args.through=="matching":return
    solve()


if __name__=="__main__":
    start=time.monotonic()
    try:main()
    finally:print(f"[both] Elapsed {time.monotonic()-start:.1f}s; all earlier inputs preserved",flush=True)
