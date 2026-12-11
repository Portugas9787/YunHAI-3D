"""Diagnose a candidate's actual walked graph without publishing a runtime.

Requires a completed binary model, its complete sampled manifest, and an audit
of those exact bytes. Uses that audit's display projection and the existing
graph/planner unchanged. Geometry rejection never enables navigation and never
suppresses the actual diagnostic A* result. Run --self-test for tiny fixtures.
No frozen.json, solve marker, runtime map, or current pointer is created.
"""
import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path
import sys
import textwrap

import numpy as np
from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "app"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from audit_all_videos_20261203 import read_manifest, validate_records
from publish_all_videos_20261203 import digest, model_hashes, geometry_gate, coverage_report, validate_network
from builder.trajectory_quality import trajectory_diagnostics
from phone_pair_tools.global_graph import build_walked_graph, plan_route


def projection_arrays(projection):
    basis, origin = np.asarray(projection["basis"], float), np.asarray(projection["origin"], float)
    if (basis.shape != (2, 3) or origin.shape != (3,) or not np.isfinite(basis).all()
            or not np.isfinite(origin).all() or not np.allclose(basis @ basis.T, np.eye(2), atol=1e-6)):
        raise ValueError("Audit display projection must contain a finite orthonormal basis and origin")
    return basis, origin


def flag_segments(graph, records, registered, quality, weak_names, chosen_edges):
    """Map split graph edges back to measured source segments; do not edit them."""
    grouped = validate_records(records)
    per_source = quality.get("per_source", {}) if quality else {}
    severe = set()
    severe_segments = []
    for source, rows in grouped.items():
        q = per_source.get(str(rows[0][4]), {}) if per_source else (quality or {})
        stamps = set(q.get("severe_jump_start_times_s", []))
        good = [r for r in rows if r[0] in registered]
        for a, b in zip(good, good[1:]):
            if a[2] in stamps:
                severe.add((a[0], b[0]))
                severe_segments.append(dict(source=source, a=a[0], b=b[0], time_a=a[2], time_b=b[2]))
    nodes = {n["id"]: n for n in graph["nodes"]}
    pieces = defaultdict(list)
    for edge in graph["edges"]:
        if edge["kind"] == "observed":
            pieces[edge["observed_edge_id"]].append(edge)
    flagged = []
    chosen = set(chosen_edges)
    for original_id, edges in pieces.items():
        ids = {e[k] for e in edges for k in ("source", "target")}
        ends = sorted((nodes[n] for n in ids if nodes[n].get("sample_index") is not None), key=lambda n:n["sample_index"])
        if len(ends) != 2:
            raise ValueError("Observed graph segment lacks its two original sampled endpoints")
        a, b = ends
        flags = []
        if (a["name"], b["name"]) in severe:
            flags.append("severe_jump")
        if a["name"] in weak_names or b["name"] in weak_names:
            flags.append("underconstrained_registered_view")
        if flags:
            flagged.append(dict(observed_edge_id=original_id, source=a["source"], a=a["name"], b=b["name"],
                time_a=a["source_time_s"], time_b=b["source_time_s"], flags=flags,
                edge_ids=[e["id"] for e in edges], chosen_edge_ids=[e["id"] for e in edges if e["id"] in chosen]))
    return severe_segments, flagged


def diagnose(rec, records, projection, primary_source="route_sample1.mp4"):
    grouped = validate_records(records)
    sources = list(dict.fromkeys(r[3] for r in records))
    if primary_source not in grouped or [grouped[s][0][4] for s in sources] != list(range(len(sources))):
        raise ValueError("Manifest needs the primary recording and consecutive source IDs in recorded order")
    if grouped[primary_source][0][4] != 0:
        raise ValueError("Primary recording must have source ID 0 so geometry gates and A* inspect the same route")
    records = sorted(records, key=lambda r:(sources.index(r[3]),r[2]))
    basis, origin = projection_arrays(projection)
    up = np.cross(basis[0], basis[1])
    registered = {im.name:im for im in rec.images.values() if im.has_pose}
    geometry_error, geometry_result = None, None
    try:
        geometry_result = geometry_gate(rec, records, [Path(s) for s in sources])
    except ValueError as error:
        geometry_error = str(error)
    # One insufficient source must not erase severe flags in other sources.
    # This is diagnostic bookkeeping only; the original gate above is unchanged.
    per_source = {}
    for source, rows in grouped.items():
        try:
            q = trajectory_diagnostics(rec, rows)
        except ValueError as error:
            q = dict(registered=sum(r[0] in registered for r in rows),usable_continuity=False,
                     error=str(error),severe_jump_count=None,severe_jump_start_times_s=[])
        per_source[str(rows[0][4])] = q
    quality = dict(per_source=per_source,units="monocular arbitrary",
                   usable_continuity=all(q["usable_continuity"] for q in per_source.values()),
                   diagnostics_complete=all("error" not in q for q in per_source.values()),
                   severe_jump_count=sum(q.get("severe_jump_count") or 0 for q in per_source.values()),
                   limitation="Known flags from independently screened sources; source-level errors remain unknown, not passes.")
    positions, heights, landmarks, valid, times, samples = [], [], [], [], [], []
    offset, previous_source, last_time = 0., None, 0.
    for name, frame, stamp, source, sid in records:
        if previous_source is not None and source != previous_source:
            offset = last_time + 2.
        previous_source = source
        times.append(stamp+offset); last_time = times[-1]
        image = registered.get(name)
        valid.append(image is not None)
        if image is not None:
            delta = image.projection_center()-origin
            positions.append((basis @ delta).tolist())
            heights.append(float(up @ delta))
            landmarks.append([int(p.point3D_id) for p in image.points2D if p.has_point3D()])
        else:
            positions.append([0.,0.]); heights.append(0.); landmarks.append([])
        samples.append(dict(name=name,source=source,source_time_s=stamp,frame=frame))
    good = np.asarray(positions)[valid]
    if not len(good) or not np.isfinite(good).all():
        raise ValueError("No finite recovered camera positions available for the diagnostic graph")
    cell = float(np.ptp(good,axis=0).max()/125.)
    if cell <= 0:
        raise ValueError("All displayed camera centers coincide; no nondegenerate network can be constructed")
    graph = build_walked_graph(positions,times,heights=heights,landmark_ids=landmarks,valid=valid,
                              cell_width=cell,source_ids=[s["source"] for s in samples])
    for node in graph["nodes"]:
        i = node.get("sample_index")
        if i is not None:
            node.update(samples[i])
    primary_nodes = [n for n in graph["nodes"] if n.get("source") == primary_source]
    graph.update(primary_source=primary_source,source_videos=sources,
                 start_node_id=primary_nodes[0]["id"] if primary_nodes else None,
                 default_goal_node_id=primary_nodes[-1]["id"] if primary_nodes else None)
    network_error = None
    try:
        validate_network(graph,records,set(registered),reconstruction=rec,coordinates=projection)
    except ValueError as error:
        network_error = str(error)
    if primary_nodes:
        plan = plan_route(graph,current_time_s=primary_nodes[0]["time_s"],goal_node_id=primary_nodes[-1]["id"])
    else:
        plan = dict(reachable=False,reason="primary_source_unregistered",path_relative_xy=[],cost=None,chosen_edges=[])
    primary_rows = grouped[primary_source]
    endpoints = dict(requested_start_sample=primary_rows[0][0],requested_goal_sample=primary_rows[-1][0],
        requested_start_registered=primary_rows[0][0] in registered,requested_goal_registered=primary_rows[-1][0] in registered,
        planned_start_sample=primary_nodes[0]["name"] if primary_nodes else None,
        planned_goal_sample=primary_nodes[-1]["name"] if primary_nodes else None,
        scope="A* uses first/last recovered primary samples, exactly as the existing builder; missing requested endpoints are disclosed.")
    endpoints["requested_endpoints_recovered"] = endpoints["requested_start_registered"] and endpoints["requested_goal_registered"]
    weak = {im.name for im in registered.values() if im.num_points3D < 3}
    severe, retained_flags = flag_segments(graph,records,registered,quality,weak,plan["chosen_edges"])
    route_flags = [f for f in retained_flags if f["chosen_edge_ids"]]
    map_status = "map_invalid" if geometry_error or network_error else "geometry_gate_passed"
    coverage = coverage_report(records,set(registered))
    graph.update(diagnostic_only=True,navigation_enabled=False,map_status=map_status,
                 geometry_error=geometry_error,network_validation_error=network_error)
    plan.update(diagnostic_only=True,navigation_enabled=False,map_status=map_status,
                candidate_route_contains_flagged_geometry=bool(route_flags))
    report = dict(diagnostic_only=True,navigation_enabled=False,map_status=map_status,
        geometry_gate_passed=geometry_error is None,geometry_error=geometry_error,network_validation_error=network_error,
        geometry_details=geometry_result,trajectory_quality=quality,projection=projection,
        sampled=len(records),registered=len(registered),source_count=len(sources),source_coverage=coverage,
        unregistered_samples=[dict(sample_index=i,**s) for i,s in enumerate(samples) if not valid[i]],
        node_count=len(graph["nodes"]),edge_count=len(graph["edges"]),component_count=graph["component_count"],
        break_counts=dict(Counter(b["reason"] for b in graph["breaks"])),
        junction_counts=dict(Counter("accepted" if c["accepted"] else "rejected" for c in graph["junction_candidates"])),
        junction_rejection_reasons=dict(Counter(c["reason"] for c in graph["junction_candidates"] if not c["accepted"])),
        endpoints=endpoints,severe_source_segments=severe,
        retained_severe_segments=[f for f in retained_flags if "severe_jump" in f["flags"]],
        retained_flagged_segments=retained_flags,candidate_route_contains_flagged_geometry=bool(route_flags),
        candidate_route_flagged_segments=route_flags,candidate_plan=plan,
        requested_A_to_B_candidate_reachable=bool(plan["reachable"] and endpoints["requested_endpoints_recovered"]),
        current_pointer_changed=False,publication_performed=False,
        limitations=["A* reachability is a property of the reconstructed recorded graph, not map acceptance or free space.",
          "Existing graph rules, thresholds and valid flags are unchanged. No synthetic gap bridges or pose masking.",
          "Local route flags cover severe source segments and registered views with fewer than three landmarks; other geometry failures remain map_invalid.",
          "All recordings are mapping inputs, with no independent pose ground truth."])
    return report, graph, plan


def font(size):
    for name in ("C:/Windows/Fonts/msyh.ttc","/mnt/c/Windows/Fonts/msyh.ttc"):
        if Path(name).is_file():
            return ImageFont.truetype(name,size)
    return ImageFont.load_default(size=size)


def render_network(graph, report, output):
    image=Image.new("RGB",(1400,1700),"#fbfcf8"); draw=ImageDraw.Draw(image)
    nodes={n["id"]:n for n in graph["nodes"]}
    points=np.array([n["xy"] for n in nodes.values()])
    center=(points.min(0)+points.max(0))/2
    extent=max(float(np.ptp(points,axis=0).max()),1e-9)*1.1
    scale=1110/extent
    def px(point): return tuple((np.asarray(point)-center)*[scale,-scale]+[700,770])
    invalid=report["map_status"]=="map_invalid"
    draw.text((30,20),"候选已记录路网 · "+("地图检查失败，仅供诊断" if invalid else "几何门槛通过，尚未发布"),font=font(30),fill="#af3541" if invalid else "#164f57")
    plan=report["candidate_plan"]
    status="可达" if plan["reachable"] else "不可达："+str(plan["reason"])
    draw.text((30,67),f"A* 候选 A→B：{status}；导航始终关闭。连通部分 {graph['component_count']}。",font=font(23),fill="#314f58")
    draw.text((30,105),"灰：已观测边  橙：A* 候选  红：已标记异常/断口端点；断口之间不补线。",font=font(20),fill="#4c656c")
    draw.text((30,139),"候选路径触及已标记异常："+("是，红色段不可当作安全路线" if report["candidate_route_contains_flagged_geometry"] else "未发现；这不代表地图已验收"),font=font(20),fill="#ae3540" if report["candidate_route_contains_flagged_geometry"] else "#4c656c")
    draw.rectangle((100,200,1300,1340),outline="#d7dfda",width=2)
    flagged={e for f in report["retained_flagged_segments"] for e in f["edge_ids"]}
    chosen=set(plan["chosen_edges"])
    for edge in sorted(graph["edges"],key=lambda e:(e["id"] in chosen,e["id"] in flagged)):
        path=edge["path_relative_xy"]
        if len(path)<2:
            continue
        color="#bf3542" if edge["id"] in flagged else "#d48822" if edge["id"] in chosen else "#bdcbc5"
        draw.line([px(p) for p in path],fill=color,width=5 if edge["id"] in chosen or edge["id"] in flagged else 2)
    breaks=[b for b in graph["breaks"] if b.get("source") in nodes and b.get("target") in nodes and b["reason"]!="recording_boundary"]
    labelled=set()
    for j,b in enumerate(sorted(breaks,key=lambda b:-b["distance"])):
        for node_id in (b["source"],b["target"]):
            x,y=px(nodes[node_id]["xy"]);draw.ellipse((x-5,y-5,x+5,y+5),outline="#bf3542",width=2)
        if j<24 and b["source"] not in labelled:
            node=nodes[b["source"]];x,y=px(node["xy"])
            text=f"S{graph['source_videos'].index(node['source'])+1} {node['source_time_s']:.2f}s {b['reason']}"
            draw.text((min(max(x+6,105),1020),min(max(y+5,205),1310)),text,font=font(13),fill="#aa3642",stroke_width=1,stroke_fill="white")
            labelled.add(b["source"])
    for key,label,color in (("start_node_id","A","#17847e"),("default_goal_node_id","B","#bc7422")):
        if graph[key] in nodes:
            x,y=px(nodes[graph[key]]["xy"]);draw.ellipse((x-14,y-14,x+14,y+14),fill=color)
            draw.text((x,y),label,font=font(20),anchor="mm",fill="white")
    for i,source in enumerate(report["source_coverage"]):
        draw.text((30+(i%3)*455,1370+(i//3)*25),f"S{i+1} {source['source']}: {source['registered']}/{source['sampled']}",font=font(16),fill="#435d62")
    y=1540
    reason=report["geometry_error"] or report["network_validation_error"] or "All geometry gates passed; this diagnostic does not publish or enable navigation."
    for line in textwrap.wrap(reason,width=140)[:3]:
        draw.text((30,y),line,font=font(15),fill="#a63743" if invalid else "#435d62");y+=24
    draw.text((30,1623),f"未注册采样 {len(report['unregistered_samples'])}；实际断口计数见 JSON。标签最多24处，所有节点/边均保留。",font=font(18),fill="#435d62")
    endpoint_note="请求起终帧均已恢复" if report["endpoints"]["requested_endpoints_recovered"] else "请求起/终帧未全部恢复；A/B仅标首末已恢复帧，不能称完整起终点可达"
    draw.text((30,1655),endpoint_note+"。单目相对尺度；此图不是占据栅格或障碍物验收。",font=font(18),fill="#435d62")
    image.save(output)


def self_test():
    from tempfile import TemporaryDirectory
    from types import SimpleNamespace as NS
    import unittest

    projection=dict(basis=[[1.,0.,0.],[0.,1.,0.]],origin=[0.,0.,0.])
    def fixture(xs, stamps=None, missing=(), weak=()):
        stamps=stamps or [i*.2 for i in range(len(xs))]
        records=[(f"f{i}",i,float(stamps[i]),"route_sample1.mp4",0) for i in range(len(xs))]
        images={i+1:NS(image_id=i+1,name=f"f{i}",has_pose=True,num_points3D=2 if i in weak else 18,
            projection_center=lambda x=x:np.array([x,0.,0.]),
            points2D=[NS(point3D_id=p,has_point3D=lambda:True) for p in range(18)])
            for i,x in enumerate(xs) if i not in missing}
        track=NS(length=lambda:len(images),elements=[NS(image_id=i) for i in images])
        rec=NS(images=images,points3D={p:NS(error=.6,track=track) for p in range(18)},
               is_valid=lambda:True,num_points3D=lambda:18,compute_mean_reprojection_error=lambda:.6)
        return rec,records
    def mixed_speed_fixture():
        xs=[i*.001+(.05 if i>=60 else 0.) for i in range(121)]
        rec,rows=fixture(xs)
        for i in range(150):
            ident=1000+i
            rec.images[ident]=NS(image_id=ident,name=f"other{i}",has_pose=True,num_points3D=18,
                projection_center=lambda i=i:np.array([i*.1,10.,0.]),
                points2D=[NS(point3D_id=p,has_point3D=lambda:True) for p in range(18)])
            rows.append((f"other{i}",i,i*.2,"other.mp4",1))
        return rec,rows
    class Tests(unittest.TestCase):
        def test_connected_candidate_remains_diagnostic(self):
            rec,rows=fixture([0.,.1,.2,.3])
            report,graph,plan=diagnose(rec,rows,projection)
            self.assertTrue(plan["reachable"]);self.assertTrue(report["geometry_gate_passed"])
            self.assertFalse(report["navigation_enabled"])
            with TemporaryDirectory() as tmp:
                out=Path(tmp)/"network.png";render_network(graph,report,out)
                with Image.open(out) as im:self.assertEqual(im.size,(1400,1700))
        def test_unregistered_sample_is_never_bridged(self):
            rec,rows=fixture([0.,.1,.2,.3,.4],missing=(2,))
            report,graph,plan=diagnose(rec,rows,projection)
            self.assertFalse(plan["reachable"]);self.assertEqual(report["sampled"],5)
            self.assertEqual(report["unregistered_samples"][0]["name"],"f2")
            self.assertIn("invalid_pose_gap",report["break_counts"])
        def test_time_gap_remains_disconnected(self):
            rec,rows=fixture([0.,.02,.04,.24,.26],stamps=[0.,.2,.4,2.4,2.6])
            report,graph,plan=diagnose(rec,rows,projection)
            self.assertFalse(plan["reachable"]);self.assertIn("time_gap",report["break_counts"])
        def test_map_invalid_keeps_actual_astar_and_flags_weak_geometry(self):
            rec,rows=fixture([0.,.1,.2,.3],weak=(1,))
            report,graph,plan=diagnose(rec,rows,projection)
            self.assertTrue(plan["reachable"]);self.assertEqual(plan["map_status"],"map_invalid")
            self.assertTrue(report["candidate_route_contains_flagged_geometry"])
            self.assertTrue(report["candidate_route_flagged_segments"])
            self.assertFalse(plan["navigation_enabled"])
        def test_severe_jump_does_not_get_masked_or_joined(self):
            xs=[i*.01 for i in range(121)];xs[60]+=100.
            rec,rows=fixture(xs)
            report,graph,plan=diagnose(rec,rows,projection)
            self.assertEqual(report["map_status"],"map_invalid")
            self.assertEqual(len(graph["nodes"]),121)
            self.assertEqual(len(report["severe_source_segments"]),2)
            self.assertFalse(plan["reachable"])
        def test_supported_crossing_uses_existing_junction_schema(self):
            xy=[[-2,0],[-1,0],[1,0],[2,0],[0,-2],[0,-1],[0,1],[0,2]]
            rec,rows=fixture(list(range(8)),stamps=[0,.5,1,1.5,10,10.5,11,11.5])
            for image,point in zip(rec.images.values(),xy):
                image.projection_center=lambda point=point:np.array([*point,0.])
            report,graph,plan=diagnose(rec,rows,projection)
            self.assertTrue(plan["reachable"])
            self.assertGreater(report["junction_counts"]["accepted"],0)
            self.assertTrue(any(n["sample_index"] is None for n in graph["nodes"]))
        def test_source_severe_retained_by_global_graph_is_reported_on_astar(self):
            # A very slow source has a relative jump; a longer, faster source
            # dominates the unchanged graph's global speed scale. Do not hide
            # the retained edge or suppress its actual A* reachability.
            rec,rows=mixed_speed_fixture()
            report,graph,plan=diagnose(rec,rows,projection)
            self.assertTrue(plan["reachable"]);self.assertEqual(report["map_status"],"map_invalid")
            self.assertTrue(report["retained_severe_segments"])
            self.assertTrue(report["candidate_route_contains_flagged_geometry"])
            self.assertIn("severe_jump",report["candidate_route_flagged_segments"][0]["flags"])
        def test_short_source_does_not_erase_another_sources_route_flags(self):
            rec,rows=mixed_speed_fixture()
            for i in range(2):
                ident=2000+i
                rec.images[ident]=NS(image_id=ident,name=f"short{i}",has_pose=True,num_points3D=18,
                    projection_center=lambda i=i:np.array([i*.1,20.,0.]),
                    points2D=[NS(point3D_id=p,has_point3D=lambda:True) for p in range(18)])
                rows.append((f"short{i}",i,i*.2,"short.mp4",2))
            report,graph,plan=diagnose(rec,rows,projection)
            self.assertTrue(plan["reachable"]);self.assertEqual(report["map_status"],"map_invalid")
            self.assertTrue(report["severe_source_segments"])
            self.assertTrue(report["candidate_route_contains_flagged_geometry"])
            self.assertIn("error",report["trajectory_quality"]["per_source"]["2"])
            self.assertEqual(report["trajectory_quality"]["per_source"]["2"]["registered"],2)
        def test_primary_must_be_source_zero_for_both_gate_and_astar(self):
            rec,rows=fixture([0.,.1,.2,.3,.4,.5])
            rows=[(name,frame,(i%3)*.2,"other.mp4" if i<3 else "route_sample1.mp4",0 if i<3 else 1)
                  for i,(name,frame,_,_,_) in enumerate(rows)]
            with self.assertRaisesRegex(ValueError,"Primary.*source ID 0"):
                diagnose(rec,rows,projection)
    result=unittest.TextTestRunner(verbosity=2).run(unittest.defaultTestLoader.loadTestsFromTestCase(Tests))
    if not result.wasSuccessful():raise SystemExit(1)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model",type=Path)
    parser.add_argument("--manifest",type=Path)
    parser.add_argument("--audit",type=Path)
    parser.add_argument("--output",type=Path)
    parser.add_argument("--self-test",action="store_true")
    args=parser.parse_args()
    if args.self_test:
        self_test();return
    if any(getattr(args,k) is None for k in ("model","manifest","audit","output")):
        parser.error("--model, --manifest, --audit and --output are required outside --self-test")
    model,output=args.model.resolve(),args.output.resolve()
    results=(ROOT/"results").resolve()
    if (not output.is_relative_to(results) or output==results or output==model
            or model in output.parents or output in model.parents):
        raise ValueError("Diagnostics require a separate child of this project's results/ directory")
    if output.exists() and any(output.iterdir()):
        raise FileExistsError("Use an empty diagnostic output directory; previous reports are never overwritten")
    audit=json.loads(args.audit.read_text(encoding="utf-8-sig"))
    before=model_hashes(model);manifest_sha=digest(args.manifest);audit_sha=digest(args.audit)
    if (audit.get("inputs",{}).get("model_file_sha256")!=before
            or audit.get("inputs",{}).get("manifest_sha256")!=manifest_sha):
        raise ValueError("Audit projection/model/manifest binding differs from the completed candidate")
    import pycolmap
    rec=pycolmap.Reconstruction(model)
    records=read_manifest(args.manifest)
    report,graph,plan=diagnose(rec,records,audit["projection"])
    if model_hashes(model)!=before or digest(args.manifest)!=manifest_sha or digest(args.audit)!=audit_sha:
        raise ValueError("Inputs changed while diagnosing; wait for all model writers to close")
    report["inputs"]=dict(model=str(model),model_file_sha256=before,manifest=str(args.manifest.resolve()),
                          manifest_sha256=manifest_sha,audit=str(args.audit.resolve()),audit_sha256=audit_sha)
    output.mkdir(parents=True,exist_ok=True)
    def save(name,data):
        (output/name).write_text(json.dumps(data,ensure_ascii=False,indent=2,allow_nan=False),encoding="utf-8")
    # Point IDs were supplied to the unchanged junction builder; omit only the
    # bulky per-node display lists after planning, never the graph evidence.
    graph["nodes"]=[{k:v for k,v in n.items() if k!="landmark_ids"} for n in graph["nodes"]]
    graph["landmark_ids_omitted_from_display_json"]=True
    save("diagnostic_graph.json",graph);save("candidate_plan.json",plan);save("diagnostic.json",report)
    render_network(graph,report,output/"network.png")
    print(json.dumps(dict(output=str(output),map_status=report["map_status"],sampled=report["sampled"],
        registered=report["registered"],component_count=graph["component_count"],
        candidate_reachable=plan["reachable"],candidate_reason=plan["reason"],
        candidate_route_contains_flagged_geometry=report["candidate_route_contains_flagged_geometry"],
        navigation_enabled=False),ensure_ascii=False,indent=2))


if __name__=="__main__":
    main()
