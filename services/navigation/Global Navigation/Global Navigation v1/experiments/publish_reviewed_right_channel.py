"""Publish a separately reviewed navigation layer without changing SfM assets."""
import argparse
import hashlib
import json
import math
from pathlib import Path
import shutil
import sys

from PIL import Image, ImageDraw, PngImagePlugin

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "map/channel_navigation_20261208"
OUTPUT = ROOT / "map/channel_navigation_outer_right_20261208"
AUDIT = ROOT / "results/right_channel_merge_20261208/geometry_audit.json"
RESULTS = AUDIT.parent
REBUILT = {"route_graph.json", "initial_plan.json", "candidate_plan.json", "network.png", "publication_result.json"}
ANNOTATION_FIELDS = {"reviewed_channels", "display_geometry"}
CONFIRMATION = {"kind": "user_explicit_same_passage", "text": "最右的路线合成一条吧 我看外侧那条就是上到下连通的？"}


def digest(path):
    result = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(4 * 1024 * 1024), b""):
            result.update(block)
    return result.hexdigest()


def json_digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, ensure_ascii=False,
                                    separators=(",", ":"), allow_nan=False).encode()).hexdigest()


def load(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def save(path, value, compact=False):
    Path(path).write_text(json.dumps(value, ensure_ascii=False, allow_nan=False,
                                   indent=None if compact else 2,
                                   separators=(",", ":") if compact else None), encoding="utf-8")


def raw_graph_value(graph):
    return {k: v for k, v in graph.items() if k not in ANNOTATION_FIELDS}


def assert_raw_graph_unchanged(source, candidate):
    if raw_graph_value(source) != raw_graph_value(candidate):
        raise ValueError("Raw graph fields changed while publishing navigation annotations")


def checked_copy(source, target, expected_sha256=None):
    source, target = Path(source), Path(target)
    before = digest(source)
    if expected_sha256 is not None and before != expected_sha256:
        raise ValueError("Source asset changed: " + str(source))
    target.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(source, target)
    if source.samefile(target) or digest(target) != before or digest(source) != before:
        raise ValueError("Independent byte-identical asset copy failed: " + str(source))
    return {"sha256": before, "bytes": source.stat().st_size, "independent_copy": True}


def staging_for(output):
    return output.with_name(output.name + ".publishing")


def prepare(source, output, audit_path):
    sys.path.insert(0, str(ROOT / "app"))
    from phone_pair_tools.reviewed_channels import make_reviewed_channel_annotation
    source, output = source.resolve(), output.resolve()
    if source == output or source in output.parents or output in source.parents:
        raise ValueError("Source and output must be separate sibling map directories")
    staging = staging_for(output)
    if output.exists() or staging.exists():
        raise FileExistsError("Output or retained publishing checkpoint already exists")
    audit = load(audit_path)
    if any(digest(source / name) != expected for name, expected in audit["bindings"].items()):
        raise ValueError("Audit does not match the exact source runtime map")
    graph = load(source / "route_graph.json")
    raw_sha = json_digest(raw_graph_value(graph))
    if "reviewed_channels" in graph:
        raise ValueError("Source already has a reviewed navigation layer")
    graph.pop("display_geometry", None)
    graph["reviewed_channels"] = make_reviewed_channel_annotation(
        graph, channel_id="right_east_20261208",
        canonical_edge_ids=audit["canonical"]["edge_ids"],
        alias_edge_groups=[{"id": a["source"], "edge_ids": a["edge_ids"]} for a in audit["aliases"]],
        original_goal_node_id="n503", confirmation=CONFIRMATION)
    if json_digest(raw_graph_value(graph)) != raw_sha:
        raise ValueError("Raw graph changed while creating the annotation")
    staging.mkdir(parents=True)
    inventory = {}
    paths = sorted(p for p in source.rglob("*") if p.is_file())
    for index, path in enumerate(paths, 1):
        if path.is_symlink():
            raise ValueError("Unexpected symlink in source assets: " + str(path))
        name = path.relative_to(source).as_posix()
        if name in REBUILT:
            inventory[name] = {"sha256": digest(path), "bytes": path.stat().st_size,
                               "action": "rebuilt_navigation_output"}
            continue
        inventory[name] = {**checked_copy(path, staging / name), "action": "copied_byte_identically"}
        print(f"Copied asset {index}/{len(paths)}: {name}", flush=True)
    checked_copy(source / "publication_result.json", staging / "source_publication_result.json",
                 inventory["publication_result.json"]["sha256"])
    save(staging / "route_graph.json", graph, compact=True)
    save(staging / "navigation_source_assets.json", inventory)
    save(staging / "navigation_prepare.json", {
        "phase": "prepared_not_published", "source": str(source), "output": str(output),
        "audit": str(audit_path.resolve()), "audit_sha256": digest(audit_path),
        "raw_graph_semantic_sha256": raw_sha,
        "annotation_sha256": json_digest(graph["reviewed_channels"]),
        "source_asset_manifest_sha256": digest(staging / "navigation_source_assets.json"),
        "current_pointer_sha256": digest(ROOT / "map/current.json") if (ROOT / "map/current.json").exists() else None,
    })
    print("Prepared navigation layer: " + str(staging), flush=True)


def ui_network_paths(graph):
    """Match index.html loadNetwork coverage and hidden-representative fallback."""
    nodes = {n["id"]: n["xy"] for n in graph["nodes"]}
    edge_ids = {e["id"] for e in graph["edges"]}
    covered, paths, hidden = set(), [], {}
    def valid(points):
        return isinstance(points, (list, tuple)) and len(points) >= 2 and all(
            isinstance(p, (list, tuple)) and len(p) >= 2 and
            all(isinstance(v, (int, float)) and math.isfinite(v) for v in p[:2]) for p in points)
    geometry = graph.get("display_geometry", {})
    if geometry.get("coordinate_frame") == "map_relative_xy" and isinstance(geometry.get("channels"), list):
        hidden = geometry.get("hidden_edge_representatives", {})
        for channel in geometry["channels"]:
            points, ids = channel.get("path_relative_xy"), channel.get("edge_ids")
            if not valid(points) or not isinstance(ids, list) or not ids or not all(i in edge_ids for i in ids):
                continue
            paths.append(points)
            covered.update(ids)
    for edge in graph["edges"]:
        if edge["id"] in covered or hidden.get(edge["id"]) in covered:
            continue
        points = edge.get("path_relative_xy", edge.get("polyline", [nodes.get(edge.get("source", edge.get("u"))),
                                                                   nodes.get(edge.get("target", edge.get("v")))]))
        if valid(points):
            paths.append(points)
    return paths


def route_segments(plan):
    if not plan.get("reachable"):
        return []
    if "navigation_path_segments_relative_xy" in plan:
        return plan["navigation_path_segments_relative_xy"]
    return [plan.get("display_path_relative_xy") or plan.get("path_relative_xy", [])]


def overlay(graph, layout, background, plan=None, ratio=3):
    image = background.convert("RGB").resize((background.width*ratio, background.height*ratio), Image.Resampling.LANCZOS)
    draw = ImageDraw.Draw(image)
    def px(point):
        return ((layout["px0"][0]+point[0]*layout["scale"])*ratio,
                (layout["px0"][1]-point[1]*layout["scale"])*ratio)
    for points in ui_network_paths(graph):
        pixels = [px(p) for p in points]
        draw.line(pixels, fill="#8ca393", width=5*ratio, joint="curve")
        draw.line(pixels, fill="#d6dfd2", width=3*ratio, joint="curve")
    if plan:
        for points in route_segments(plan):
            if len(points) >= 2:
                draw.line([px(p) for p in points], fill="#d4862f", width=5*ratio, joint="curve")
    nodes = {n["id"]: n for n in graph["nodes"]}
    x, y = px(nodes[graph["default_goal_node_id"]]["xy"])
    draw.ellipse((x-7*ratio,y-7*ratio,x+7*ratio,y+7*ratio), fill="#c96725", outline="white", width=2*ratio)
    return image


def render_compare(source_graph, graph, folder, results):
    from builder.background import font
    layout = load(folder / "coordinates.json")
    with Image.open(folder / "planning_background.png") as background:
        before = overlay(source_graph, layout, background)
        after = overlay(graph, layout, background)
    # One crop rectangle for both views, containing the entire reviewed interval and unchanged goal.
    xmin, xmax, ymin, ymax = 3.1, 8.0, 4.5, 10.8
    scale, origin = layout["scale"], layout["px0"]
    box = (round((origin[0]+xmin*scale)*3), round((origin[1]-ymax*scale)*3),
           round((origin[0]+xmax*scale)*3), round((origin[1]-ymin*scale)*3))
    crops = [image.crop(box) for image in [before, after]]
    width, height = crops[0].size
    canvas = Image.new("RGB", (width*2+100, height+220), "#fbfcf9")
    draw = ImageDraw.Draw(canvas)
    draw.text((30,18), "右侧通道：同坐标、同缩放的导航表示对照", font=font(29,True), fill="#173b43")
    for index,(crop,title) in enumerate(zip(crops,["合并前：多次记录的路线", "合并后：外侧一条主线"])):
        x=30+index*(width+40)
        draw.text((x,68), title, font=font(24,True), fill="#173b43")
        canvas.paste(crop,(x,110))
    draw.text((30,height+130), "橙点为原终点 n503；保留记录断口与未纳入合并的路段。", font=font(21), fill="#334a50")
    draw.text((30,height+165), "此处只合并人工确认的通道表示；定位点云、原始轨迹和三维模型未改变。", font=font(19), fill="#536a70")
    results.mkdir(parents=True,exist_ok=True)
    canvas.save(results / "right_channel_before_after.png")
    return {"crop_xy_bounds": [xmin,xmax,ymin,ymax], "same_coordinate_scale": True,
            "rendering": "index.html loadNetwork channels + covered + hidden representative raw-edge fallback",
            "before_network_paths": len(ui_network_paths(source_graph)), "after_network_paths": len(ui_network_paths(graph))}


def finalize(source, output, results):
    sys.path.insert(0, str(ROOT / "app"))
    from phone_pair_tools.channel_geometry import derive_channel_geometry
    from phone_pair_tools.global_graph import prepare_route_graph, plan_route
    from phone_pair_tools.map_store import read_map
    from phone_pair_tools.reviewed_channels import ReviewedChannels
    source, output = source.resolve(), output.resolve()
    staging = staging_for(output)
    if output.exists():
        raise FileExistsError("Refusing to replace a published map")
    prepared = load(staging / "navigation_prepare.json")
    if prepared["source"] != str(source) or prepared["output"] != str(output):
        raise ValueError("Prepared source/output identity differs")
    manifest = load(staging / "navigation_source_assets.json")
    if digest(staging / "navigation_source_assets.json") != prepared["source_asset_manifest_sha256"]:
        raise ValueError("Prepared source manifest changed")
    for name, record in manifest.items():
        if digest(source / name) != record["sha256"]:
            raise ValueError("Source asset changed after preparation: " + name)
        if record["action"] == "copied_byte_identically" and digest(staging / name) != record["sha256"]:
            raise ValueError("Copied localization asset changed: " + name)
    graph = load(staging / "route_graph.json")
    source_graph = load(source / "route_graph.json")
    if (json_digest(raw_graph_value(graph)) != prepared["raw_graph_semantic_sha256"]
            or json_digest(graph["reviewed_channels"]) != prepared["annotation_sha256"]):
        raise ValueError("Prepared graph or annotation changed")
    graph.pop("display_geometry", None)
    graph["display_geometry"] = ReviewedChannels(graph).display_geometry(derive_channel_geometry(graph))
    if graph["display_geometry"].get("reviewed_channel_id") != "right_east_20261208":
        raise RuntimeError("Reviewed display hook is not ready; prepared copy retained")
    geometry = graph["display_geometry"]
    canonical = set(graph["reviewed_channels"]["canonical_edge_ids"])
    aliases = {e for g in graph["reviewed_channels"]["alias_edge_groups"] for e in g["edge_ids"]}
    main = [c for c in geometry["channels"] if canonical.intersection(c["edge_ids"])]
    covered = {e for c in geometry["channels"] for e in c["edge_ids"]}
    if (len(main) != 1 or set(main[0]["edge_ids"]) != canonical or aliases.intersection(covered)
            or any(geometry["hidden_edge_representatives"].get(e) not in canonical for e in aliases)):
        raise ValueError("Reviewed interval is not represented by one covered canonical channel")
    assert_raw_graph_unchanged(source_graph, graph)
    start = next(n for n in graph["nodes"] if n["id"] == graph["start_node_id"])
    plan = plan_route(prepare_route_graph(graph), current_time_s=start["time_s"])
    if not plan.get("reachable") or plan.get("reviewed_channel_id") != "right_east_20261208":
        raise ValueError("Reviewed initial route was not generated/reachable")
    save(staging / "route_graph.json", graph, compact=True)
    save(staging / "initial_plan.json", plan)
    save(staging / "candidate_plan.json", dict(plan, diagnostic_only=True, geometry_status=graph["geometry_status"]))
    layout = load(staging / "coordinates.json")
    with Image.open(staging / "planning_background.png") as background:
        image = overlay(graph, layout, background, plan, ratio=2)
    metadata = PngImagePlugin.PngInfo()
    metadata.add_text("navigation_layer_kind", "user_reviewed_same_passage")
    metadata.add_text("route_graph_sha256", digest(staging / "route_graph.json"))
    image.save(staging / "network.png", pnginfo=metadata)
    source_graph.pop("display_geometry", None)
    source_graph["display_geometry"] = derive_channel_geometry(source_graph)
    comparison = render_compare(source_graph, graph, staging, results)
    assert_raw_graph_unchanged(source_graph, graph)
    if json_digest(raw_graph_value(graph)) != prepared["raw_graph_semantic_sha256"]:
        raise ValueError("Raw graph mutated during routing/display generation")
    read_map(staging)
    current = ROOT / "map/current.json"
    if (digest(current) if current.exists() else None) != prepared["current_pointer_sha256"]:
        raise ValueError("Default pointer changed concurrently; publication retained for review")
    proof = dict(schema_version=1, kind="user_reviewed_navigation_representation", source_map=str(source),
        source_graph_sha256=manifest["route_graph.json"]["sha256"],
        route_graph_sha256=digest(staging/"route_graph.json"),
        source_asset_manifest_sha256=digest(staging/"navigation_source_assets.json"),
        geometry_audit_sha256=prepared["audit_sha256"],
        raw_graph_semantic_sha256=prepared["raw_graph_semantic_sha256"],
        raw_nodes_edges_breaks_goal_and_other_graph_fields_unchanged=True,
        localization_asset_copies_byte_identical=True, all_copies_independent=True,
        copied_asset_count=sum(r["action"]=="copied_byte_identically" for r in manifest.values()),
        canonical_observed_subedges=len(graph["reviewed_channels"]["canonical_edge_ids"]),
        alias_observed_subedges=sum(len(g["edge_ids"]) for g in graph["reviewed_channels"]["alias_edge_groups"]),
        original_goal_node_id="n503", initial_plan_reachable=plan["reachable"], default_pointer_changed=False,
        new_sfm_or_localization_fitting_performed=False, source_publication_result="source_publication_result.json",
        fixed_route_role="Unchanged source recorded-walk reference; reviewed global plan is initial_plan.json",
        independent_validation_performed=False, comparison=comparison,
        implementation_sha256={name:digest(ROOT/name) for name in ["app/phone_pair_tools/reviewed_channels.py",
            "app/phone_pair_tools/channel_geometry.py","app/phone_pair_tools/global_graph.py","app/index.html"]})
    save(staging / "navigation_layer.json", proof)
    save(staging / "publication_result.json", dict(kind=proof["kind"], source_map=source.name,
        initial_plan_reachable=plan["reachable"], default_pointer_changed=False,
        localization_assets_changed=False, raw_geometry_changed=False, independent_validation_performed=False,
        navigation_layer_sha256=digest(staging / "navigation_layer.json")))
    staging.rename(output)
    print(json.dumps({"output":str(output),"initial_plan_reachable":True,"raw_geometry_changed":False,
                      "default_pointer_changed":False,"comparison":str(results/"right_channel_before_after.png")},ensure_ascii=False),flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=["prepare", "finalize"])
    parser.add_argument("--source", type=Path, default=SOURCE)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    parser.add_argument("--audit", type=Path, default=AUDIT)
    parser.add_argument("--results", type=Path, default=RESULTS)
    args = parser.parse_args()
    if args.stage == "prepare":
        prepare(args.source, args.output, args.audit)
    else:
        finalize(args.source, args.output, args.results)
