"""Read-only overlap audit for the preserved route1/route2 reconstructions."""
import csv
import json
from collections import Counter, defaultdict
from pathlib import Path
import sqlite3

import numpy as np
import pycolmap as pc

ROOT = Path(__file__).resolve().parent
STAGE = ROOT / ".cache/route_samples_merged/reconstruction"
MODEL = ROOT / ".cache/route_samples_merged/focal-refined/sparse/0"
OUTPUT = ROOT / ".cache/anchor_route_sample1/cross_recording_support.json"


def spans(times):
    groups = []
    for t in sorted(set(times)):
        if not groups or t - groups[-1][-1] > 2:
            groups.append([t])
        else:
            groups[-1].append(t)
    return [[round(g[0], 3), round(g[-1], 3), len(g)] for g in groups]


def main():
    with (STAGE / "frames.csv").open(encoding="utf-8-sig") as stream:
        records = {r["name"]: r for r in csv.DictReader(stream)}
    with sqlite3.connect((STAGE / "database.db").as_uri() + "?mode=ro", uri=True) as sql:
        names = dict(sql.execute("SELECT image_id,name FROM images"))
        verified = []
        for pair_id, count in sql.execute("SELECT pair_id,rows FROM two_view_geometries WHERE rows>=15"):
            a, b = pair_id // 2147483647, pair_id % 2147483647
            ra, rb = records[names[a]], records[names[b]]
            if ra["source_id"] == rb["source_id"]:
                continue
            if ra["source_id"] != "0":
                a, b = b, a
                ra, rb = rb, ra
            verified.append(dict(a=a, b=b, t1=float(ra["time"]), t2=float(rb["time"]), inliers=count))
    rec = pc.Reconstruction(MODEL)
    pair_inliers = {(p["a"],p["b"]): p["inliers"] for p in verified}
    by_id = {im.image_id: records[im.name] for im in rec.images.values() if im.has_pose}
    point_sets = {im.image_id: {im.point2D(int(i)).point3D_id for i in im.get_observation_point2D_idxs()}
                  for im in rec.images.values() if im.has_pose}
    point_other_views, shared_by_image = {}, defaultdict(set)
    good_points = set()
    for pid, point in rec.points3D.items():
        left = [e.image_id for e in point.track.elements if by_id[e.image_id]["source_id"] == "0"]
        right = [e.image_id for e in point.track.elements if by_id[e.image_id]["source_id"] == "1"]
        if not left or not right:
            continue
        point_other_views[pid] = right
        if point.track.length() >= 3 and 0 <= point.error <= 2:
            good_points.add(pid)
        for image_id in left:
            shared_by_image[image_id].add(pid)

    def pair_detail(pair):
        result = {"route1_s": round(pair["t1"], 3), "route2_s": round(pair["t2"], 3), "verified_inliers": pair["inliers"]}
        common = point_sets.get(pair["a"], set()) & point_sets.get(pair["b"], set())
        good = common & good_points
        result.update(shared_3d_landmarks=len(common), shared_3d_error_le_2px=len(good))
        if good:
            xyz = np.stack([rec.point3D(pid).xyz for pid in good])
            ray_a = xyz - rec.image(pair["a"]).projection_center()
            ray_b = xyz - rec.image(pair["b"]).projection_center()
            cos = np.sum(ray_a * ray_b, axis=1) / (np.linalg.norm(ray_a, axis=1) * np.linalg.norm(ray_b, axis=1))
            angles = np.degrees(np.arccos(np.clip(cos, -1, 1)))
            result["model_ray_angle_deg_p25_p50_p75"] = np.percentile(angles, [25, 50, 75]).tolist()
        return result

    def region(label, start, end):
        ids = [i for i,r in by_id.items() if r["source_id"] == "0" and start <= float(r["time"]) <= end]
        pairs = [p for p in verified if start <= p["t1"] <= end]
        strong = [p for p in pairs if p["inliers"] >= 24]
        shared = set().union(*(shared_by_image[i] for i in ids)) if ids else set()
        other_ids = set().union(*(set(point_other_views[pid]) for pid in shared)) if shared else set()
        counts = [len(shared_by_image[i] & good_points) for i in ids]
        per_image = [dict(time_s=round(float(by_id[i]["time"]), 3), good_shared_landmarks=len(shared_by_image[i] & good_points)) for i in ids]
        covisibility = Counter((i,j) for i in ids for pid in shared_by_image[i] & good_points
                               for j in point_other_views[pid])
        common_pairs = [pair_detail(dict(a=a,b=b,t1=float(by_id[a]["time"]),t2=float(by_id[b]["time"]),
                            inliers=pair_inliers.get((a,b)))) for (a,b),count in covisibility.most_common(4)]
        return dict(label=label, interval_s=[start,end], registered_source1_views=len(ids),
                    pairs_15=len(pairs), pairs_24=len(strong),
                    source1_views_in_pairs_24=len({p["a"] for p in strong}),
                    source2_pair_time_spans=spans(p["t2"] for p in strong),
                    source2_3d_time_spans=spans(float(by_id[i]["time"]) for i in other_ids),
                    unique_shared_3d=len(shared), unique_shared_3d_error_le_2px=len(shared & good_points),
                    source1_views_with_good_shared_3d=sum(n>0 for n in counts),
                    source1_views_with_at_least_24_good_shared_3d=sum(n>=24 for n in counts),
                    good_shared_3d_per_view_p0_p50_p100=np.percentile(counts,[0,50,100]).tolist() if counts else [],
                    strongest_pairs=[pair_detail(p) for p in sorted(pairs,key=lambda p:-p["inliers"])[:8]],
                    strongest_actual_covisibility=common_pairs,
                    per_source1_view=sorted(per_image,key=lambda r:r["time_s"]))

    windows = []
    for name,a,b in [("jump55",54.8633333333,55.0966666667),("jump147",147.125,147.3583333333),
                     ("jump158",157.7566666667,158.89),("jump181",181.2883333333,181.4883333333)]:
        windows.append(region(name + "_pm3s",a-3,b+3))
        windows.append(region(name + "_before",a-3,a))
        windows.append(region(name + "_after",b,b+3))
    blocks = [region(name,a,b) for name,a,b in [
        ("weak_old_30_36",30.798,35.966), ("weak_old_53_71",53.129,71.296),
        ("weak_old_108_125",107.726,125.259), ("weak_old_146_162",146.224,161.958),
        ("weak_old_167_185",166.889,185.489), ("zero_old_55_70",54.862,70.229),
        ("between_jumps_147_158",147.358,157.757), ("between_jumps_159_181",158.89,181.489)]]
    report = dict(database=str(STAGE / "database.db"), model=str(MODEL),
                  explanation="Read-only support audit. Shared landmarks are actual common feature tracks in the preserved merged model; ray angles depend on that failed model and are not independent proof of geometry accuracy.",
                  total_cross_pairs_15=len(verified), total_cross_pairs_24=sum(p["inliers"]>=24 for p in verified),
                  total_cross_landmarks=len(point_other_views), boundary_windows=windows, unsupported_blocks=blocks)
    OUTPUT.write_text(json.dumps(report,indent=2),encoding="utf-8")
    for entry in windows + blocks:
        if entry["label"].endswith(("before","after")):
            continue
        print(json.dumps({k:v for k,v in entry.items() if k not in ("per_source1_view","strongest_pairs","strongest_actual_covisibility")},ensure_ascii=False),flush=True)
    print(f"Saved {OUTPUT}")


if __name__ == "__main__":
    main()
