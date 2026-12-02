"""Produce the localization assets and the fixed route for a new recording."""
import csv
import hashlib
import json

import cv2
import numpy as np
from PIL import Image
from PIL.PngImagePlugin import PngInfo

from phone_pair_tools.route_guidance import RouteGuidance
from . import orb_builder, refill_builder
from .background import make_background
from .publish_map import export_runtime_map


def write_route(stage, layout, primary):
    """Follow the first recording, using map-relative coordinates throughout."""
    path = np.asarray(layout["route"], dtype=np.float64)
    times = np.asarray(layout["frame_times"], dtype=np.float64)
    if len(path) < 3 or not np.isfinite(path).all() or np.any(np.diff(times) <= 0):
        raise ValueError("The primary recording lacks an ordered, connected route.")
    extent = float(np.ptp(path, axis=0).max())
    if extent < 1e-6:
        raise ValueError("The primary recording contains no measurable walk.")
    # Express the route on a relative grid, with about 125 cells across the walk.
    # The original measured path remains in coordinates.json for map display.
    cell = extent / 125
    simplified = cv2.approxPolyDP(path.astype(np.float32)[:, None, :], cell * 1.1, False).reshape(-1, 2)
    if len(simplified) < 2:
        raise ValueError("The primary recording needs distinct start and destination points.")
    route = dict(mode="recorded_walk", reference="native_first_to_last", source_video=primary,
                 units="monocular map units", cell_width_new_map_units=cell,
                 path_relative_xy=simplified.astype(float).tolist())
    for file, key in (("frozen.json", "map_frozen_sha256"), ("coordinates.json", "map_coordinates_sha256")):
        route[key] = hashlib.sha256((stage / file).read_bytes()).hexdigest()
    RouteGuidance(route)
    (stage / "fixed_route.json").write_text(json.dumps(route, ensure_ascii=False, indent=2), encoding="utf-8")
    tags = PngInfo()
    for key in ("map_frozen_sha256", "map_coordinates_sha256"):
        tags.add_text(key, route[key])
    tags.add_text("background_type", "projected visual landmarks; traversability unknown")
    image_file = stage / "planning_background.png"
    with Image.open(image_file) as source:
        image = source.copy()
    image.save(image_file, pnginfo=tags)


def build_assets(stage, output, *, dense=False, observer=None):
    model = stage / "sparse/0"
    manifest = json.loads((stage / "frozen.json").read_bytes())
    primary = manifest.get("route_video", manifest["reference_file"])
    if observer:
        observer("orb")
    print("Building the ORB landmark index...", flush=True)
    with (stage / "frames.csv").open(encoding="utf-8-sig", newline="") as handle:
        rows = list(csv.DictReader(handle))
    orb_builder.build(model, stage / "images", stage / "orb_global.npz",
                      source_frames={row["name"]: int(row["frame"]) for row in rows},
                      source_by_name={row["name"]: row.get("source", "") for row in rows})
    if observer:
        observer("patches")
    print("Building reference patches...", flush=True)
    refill_builder.build(stage, stage / "refill_bank.npz")
    if observer:
        observer("basemap")
    layout = make_background(model, stage, stage, primary, dense=dense)
    write_route(stage, layout, primary)
    if observer:
        observer("search")
    print("Saving localization indexes and the recorded route...", flush=True)
    supplement = None
    if len(manifest.get("training_sources", [])) > 1:
        from .supplement import build_supplement
        supplement = build_supplement(stage)
    export_runtime_map(stage, output, supplemental_bank=supplement)
