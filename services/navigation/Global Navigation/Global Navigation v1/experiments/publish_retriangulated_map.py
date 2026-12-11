"""Package independently triangulated landmarks beside the established map geometry."""

import argparse
import hashlib
import json
from pathlib import Path
import shutil
import sys

import numpy as np


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "app"))
from builder.supplemental_cache import prepare_supplemental_cache
from phone_pair_tools.map_store import read_map
from server import load_display_assets
from tracker.navigation_assets import read_bank_arrays


BASE = ROOT / "map/channel_navigation_sample8_video11_20261210"
HELD_OUT = {f"video{i}" for i in range(7, 11)}


def digest(path):
    with path.open("rb") as data:
        return hashlib.file_digest(data, "sha256").hexdigest()


def read_bank(path):
    with np.load(path, allow_pickle=False) as bank:
        return {name: bank[name] for name in bank.files}


def diverse_descriptors(labels, descriptors, limit):
    """Keep every landmark searchable without filling its nearest-neighbor list with itself."""
    order = np.argsort(labels, kind="stable")
    split = np.flatnonzero(np.diff(labels[order])) + 1
    selected = []
    for rows in np.split(order, split):
        if len(rows) <= limit:
            selected.extend(rows)
            continue
        values = descriptors[rows].astype(np.float32)
        center = values.mean(axis=0)
        current = int(np.argmin(np.sum((values-center)**2, axis=1)))
        separation = np.full(len(rows), np.inf)
        for _ in range(limit):
            selected.append(rows[current])
            separation = np.minimum(separation, np.sum((values-values[current])**2, axis=1))
            separation[current] = -1
            current = int(np.argmax(separation))
    return np.sort(selected)


def merge_banks(base, addition, views_per_point=None, *, held_out=HELD_OUT):
    if str(addition["frozen_sha256"].item()) != str(base["frozen_sha256"].item()):
        raise ValueError("Landmarks are in a different map coordinate system")
    refs = addition["ref_names"]
    rows = addition["ref_ids"]
    names = [str(name) for name in refs]
    if not names or len(set(names)) != len(names):
        raise ValueError("Expected unique reconstructed reference frame names")
    for name in names:
        source, separator, frame = Path(name).stem.rpartition("_")
        if (not separator or not frame.isdecimal() or Path(name).name != name
                or source.lower() in held_out):
            raise ValueError(f"Invalid or held-out reconstruction reference: {name}")
    labels, index, inverse = np.unique(addition["landmark_ids"], return_index=True, return_inverse=True)
    if (rows.ndim != 1 or not np.issubdtype(rows.dtype, np.integer) or len(rows) < 18
            or rows.min() < 0 or rows.max() >= len(refs)
            or addition["landmark_ids"].shape != rows.shape
            or addition["desc"].shape != (len(rows), 128) or addition["desc"].dtype != np.uint8
            or addition["xyz"].shape != (len(rows), 3) or not np.isfinite(addition["xyz"]).all()
            or not np.array_equal(addition["xyz"], addition["xyz"][index[inverse]])):
        raise ValueError("Invalid reconstructed landmark observations")
    distinct = np.unique(np.column_stack((inverse, rows)), axis=0)
    if (np.bincount(distinct[:, 0], minlength=len(labels)) < 3).any():
        raise ValueError("Reconstructed landmarks must have three independent views")

    ref_names = base["ref_names"].tolist()
    camera_ids = base["camera_ids"].tolist()
    positions = {name: i for i, name in enumerate(ref_names)}
    new_cameras = addition.get("camera_ids", np.zeros(len(refs), np.int32))
    for name, camera in zip(names, new_cameras, strict=True):
        if name not in positions:
            positions[name] = len(ref_names)
            ref_names.append(name)
            camera_ids.append(int(camera))
    ref_map = np.array([positions[name] for name in names], np.int32)
    first_new_id = int(base["landmark_ids"].max()) + 1
    selected = (slice(None) if views_per_point is None
                else diverse_descriptors(inverse, addition["desc"], views_per_point))
    return dict(frozen_sha256=base["frozen_sha256"], ref_names=np.asarray(ref_names),
                camera_ids=np.array(camera_ids, np.int32),
                ref_ids=np.r_[base["ref_ids"], ref_map[rows[selected]]],
                landmark_ids=np.r_[base["landmark_ids"], first_new_id + inverse[selected]],
                xyz=np.vstack((base["xyz"], addition["xyz"][selected].astype(np.float32))),
                desc=np.vstack((base["desc"], addition["desc"][selected]))), len(labels)


def append_refill(base, additional, output):
    with_added = read_bank_arrays(additional)
    original = read_bank_arrays(base)
    if set(original) != set(with_added) or not np.array_equal(original["K"], with_added["K"]):
        raise ValueError("Reference patches must use the original camera and patch layout")
    new = {"K": original["K"]}
    n_original, n_added = len(original["counts"]), len(with_added["counts"])
    for name in original.keys() - {"K"}:
        before, after = original[name], with_added[name]
        if before.shape != (n_original, *after.shape[1:]) or len(after) != n_added:
            raise ValueError(f"Reference patch array does not fit: {name}")
        new[name] = np.concatenate((before, after.astype(before.dtype, copy=False)))
    np.savez(output, **new)
    return n_added


def publish(base, artifact, report_path, destination, patches=None, views_per_point=None, *, add_source=None):
    if destination.exists():
        raise FileExistsError(destination)
    stage = destination.with_name(destination.name + ".staging")
    manifest = json.loads((base / "map_extension.json").read_bytes())
    frozen = digest(base / "frozen.json")
    if manifest["frozen_sha256"] != frozen:
        raise ValueError("The existing map extension has an invalid coordinate fingerprint")
    old = read_bank(base / "supplemental.npz")
    rebuilt = read_bank(artifact)
    reconstruction = json.loads(report_path.read_bytes())
    training_files = {row["file"].casefold()
                      for row in json.loads((base / "frozen.json").read_bytes())["training_sources"]}
    training_files.update(row["source"].casefold() for row in manifest["sources"])
    training_files.add(manifest["source_file"].casefold())
    held_out = HELD_OUT.copy()
    archive_name = "triangulated_landmarks.npz"
    if add_source is not None:
        source_name = add_source.name
        if (source_name.casefold() in training_files or reconstruction["source"] != source_name
                or reconstruction["source_sha256"] != digest(add_source)
                or reconstruction["frozen_sha256"] != frozen):
            raise ValueError("The new training footage does not match the aligned reconstruction")
        held_out.discard(add_source.stem.casefold())
        training_files.add(source_name.casefold())
        archive_name = f"triangulated_{add_source.stem}_landmarks.npz"
    merged, landmarks = merge_banks(old, rebuilt, views_per_point, held_out=held_out)
    verified = {name.rpartition("_")[0].casefold() + ".mp4" for name in rebuilt["ref_names"].tolist()}
    if not verified <= training_files:
        raise ValueError(f"Unapproved reconstruction sources: {sorted(verified - training_files)}")
    shutil.copytree(base, stage, ignore=shutil.ignore_patterns("supplemental"))
    np.savez_compressed(stage / "supplemental.npz", **merged)
    shutil.copy2(artifact, stage / archive_name)
    if add_source is not None:
        if source_name.casefold() not in verified:
            raise ValueError("The approved source has no reconstructed reference views")
        counts = {key:reconstruction[key] for key in ("sampled", "registered", "retained_views")}
        manifest["sources"].append(dict(source=source_name, sha256=reconstruction["source_sha256"],
                                        role="localization_only", **counts))
        if "triangulation" in manifest:
            manifest["prior_triangulation"] = manifest["triangulation"]
        graph_path = stage / "route_graph.json"
        graph = json.loads(graph_path.read_bytes())
        graph["localization_sources"].append(source_name)
        graph["localization_only_sources"].append(source_name)
        source_counts = dict(sampled=counts["sampled"], registered=counts["registered"],
                             unknown=counts["sampled"]-counts["registered"])
        graph["source_coverage"].append(dict(source=source_name, role="localization_only", **source_counts))
        for role in ("localization", "localization_only"):
            tally = graph["source_role_counts"][role]
            tally["sources"] += 1
            for key,value in source_counts.items():
                tally[key] += value
        graph_path.write_text(json.dumps(graph, ensure_ascii=False, separators=(",", ":"))+"\n",
                              encoding="utf-8")
        manifest["route_graph_sha256"] = digest(graph_path)
    patch_views = 0
    if patches is not None:
        patch_report = json.loads(patches.with_suffix(".json").read_bytes())
        if patch_report["frozen_sha256"] != frozen or patch_report["bank_sha256"] != digest(artifact):
            raise ValueError("Reference patches were built from a different landmark bank")
        patch_views = append_refill(base / "refill_bank.npz", patches, stage / "refill_bank.npz")
    tree = prepare_supplemental_cache(stage, stage / "supplemental.npz")
    package = stage / "supplemental"
    package.mkdir()
    shutil.copy2(tree, package / tree.name)
    shutil.copy2(tree.parent / "current", package / "current")
    manifest.update(mode="incremental_verified_triangulation", base=base.name,
                    supplemental_sha256=digest(stage / "supplemental.npz"),
                    global_reference_views=len(merged["ref_names"]),
                    global_reference_descriptors=len(merged["desc"]),
                    triangulation=dict(landmarks=landmarks, observations=len(rebuilt["desc"]),
                                       indexed_observations=len(merged["desc"])-len(old["desc"]),
                                       indexed_views_per_point=views_per_point,
                                       sources=sorted(verified), patch_views=patch_views, evidence=reconstruction,
                                       archive=archive_name, sha256=digest(stage / archive_name)))
    (stage / "map_extension.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n",
                                             encoding="utf-8")
    layout, _, _ = load_display_assets(read_map(stage))
    if layout["geometry_status"] != "passed" or not layout["initial_plan"]["reachable"]:
        raise ValueError("The rebuilt map did not preserve usable navigation geometry")
    stage.rename(destination)
    print(f"{destination.name}: {landmarks} new landmarks, {len(rebuilt['desc'])} observations", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("artifact", type=Path)
    parser.add_argument("report", type=Path)
    parser.add_argument("destination", type=Path)
    parser.add_argument("--base", type=Path, default=BASE)
    parser.add_argument("--patches", type=Path)
    parser.add_argument("--index-views-per-point", type=int, choices=range(3, 8))
    parser.add_argument("--add-source", type=Path, help="Explicitly authorized new training video")
    args = parser.parse_args()
    publish(args.base.resolve(), args.artifact.resolve(), args.report.resolve(), args.destination.resolve(),
            args.patches.resolve() if args.patches else None, args.index_views_per_point,
            add_source=args.add_source.resolve() if args.add_source else None)
