"""Publish just the measured map data consumed by the navigation runtime."""
import hashlib
import json
import os
from pathlib import Path
import shutil
import struct
import tempfile


def _copy_view_poses(source, destination):
    """Keep COLMAP image IDs, names and exact camera poses, dropping unused 2-D tracks."""
    size = source.stat().st_size
    with source.open("rb") as src, destination.open("xb") as dst:
        header = src.read(8)
        count, = struct.unpack("<Q", header)
        dst.write(header)
        for _ in range(count):
            pose = src.read(64)
            if len(pose) != 64:
                raise ValueError("Truncated reference camera pose")
            dst.write(pose)
            name = bytearray()
            while True:
                char = src.read(1)
                if not char:
                    raise ValueError("Truncated reference camera name")
                name.extend(char)
                if char == b"\0":
                    break
            dst.write(name)
            npoints, = struct.unpack("<Q", src.read(8))
            if src.tell() + npoints * 24 > size:
                raise ValueError("Truncated reference camera observations")
            src.seek(npoints * 24, os.SEEK_CUR)
            dst.write(struct.pack("<Q", 0))
        if src.tell() != size:
            raise ValueError("Unexpected trailing reference camera data")


def _write_sources(build_dir, destination, index_key):
    from builder.sift_cache import portable_source_manifest
    from phone_pair_tools.sift_cache import cache_key

    entries = portable_source_manifest(build_dir)
    frozen_sha = hashlib.sha256((build_dir / "frozen.json").read_bytes()).hexdigest()

    def matches(entries):
        return cache_key({name: stats[:2] for name, stats in entries.items()}, frozen_sha) == index_key

    original = build_dir / "localization_cache/portable-sources.json"
    if not matches(entries) and original.is_file():
        previous = json.loads(original.read_bytes())
        for name, (size, _, sha) in entries.items():
            saved = previous.get(name)
            if isinstance(saved, list) and len(saved) == 3 and saved[0] == size and saved[2] == sha:
                entries[name] = saved
    if not matches(entries):
        raise ValueError("SIFT index does not match this reconstruction and runtime")
    destination.write_text(json.dumps(entries, indent=2), encoding="utf-8")


def export_runtime_map(build_dir, destination, *, sift_index=None, supplemental_bank=None,
                       reference_image=None, coordinate_file=None):
    """Export a complete build into a new relocatable directory; publish only after all files exist.

    sift_index is the generation directory returned by prepare_sift_cache(). The optional
    display paths let an existing reconstruction be exported with its original coordinate hash.
    """
    from builder.sift_cache import prepare_sift_cache

    build_dir, destination = Path(build_dir), Path(destination)
    if destination.exists():
        raise FileExistsError(f"Map destination already exists: {destination}")
    destination.parent.mkdir(parents=True, exist_ok=True)
    model = build_dir / "sparse/0"
    sift_index = Path(sift_index) if sift_index else prepare_sift_cache(build_dir, model)
    reference_image = Path(reference_image) if reference_image else build_dir / "reference.png"
    coordinate_file = Path(coordinate_file) if coordinate_file else build_dir / "coordinates.json"
    with tempfile.TemporaryDirectory(prefix=".export-", dir=destination.parent) as temp:
        stage = Path(temp) / "map"
        runtime_model = stage / "sparse/0"
        runtime_model.mkdir(parents=True)
        shutil.copy2(model / "cameras.bin", runtime_model)
        _copy_view_poses(model / "images.bin", runtime_model / "images.bin")
        for filename in ("frozen.json", "orb_global.npz", "refill_bank.npz"):
            shutil.copy2(build_dir / filename, stage)
        query_prior = build_dir / "query_camera.json"
        if query_prior.is_file():
            shutil.copy2(query_prior, stage)
        shutil.copy2(reference_image, stage / "reference.png")
        shutil.copy2(coordinate_file, stage / "coordinates.json")

        route_file = build_dir / "fixed_route.json"
        if route_file.exists():
            route = json.loads(route_file.read_bytes())
            for filename, key in (("frozen.json", "map_frozen_sha256"), ("coordinates.json", "map_coordinates_sha256")):
                if hashlib.sha256((stage / filename).read_bytes()).hexdigest() != route[key]:
                    raise ValueError(f"Route checksum differs for {filename}")
            shutil.copy2(route_file, stage)
        plan_image = build_dir / "planning_background.png"
        if plan_image.exists():
            shutil.copy2(plan_image, stage)

        sift = stage / "sift"
        sift.mkdir()
        for filename in ("index.json", "world.npy", "global.npy", "trees.flann", "views.npy", "ids.npy", "offsets.npy"):
            shutil.copy2(sift_index / filename, sift)
        index_info = json.loads((sift / "index.json").read_bytes())
        _write_sources(build_dir, sift / "sources.json", index_info["key"])
        if supplemental_bank is not None:
            from builder.supplemental_cache import prepare_supplemental_cache

            supplemental_bank = Path(supplemental_bank)
            tree = prepare_supplemental_cache(build_dir, supplemental_bank)
            directory = stage / "supplemental"
            directory.mkdir()
            shutil.copy2(supplemental_bank, stage / "supplemental.npz")
            shutil.copy2(tree, directory)
            shutil.copy2(tree.parent / "current", directory)
        # A concurrent publication must never overwrite an existing destination.
        stage.rename(destination)
    return destination
