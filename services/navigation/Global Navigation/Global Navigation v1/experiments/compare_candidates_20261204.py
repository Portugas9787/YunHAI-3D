"""Summarize recorded candidate evidence. Reads JSON only; never opens a model/DB.

Rerun after the augmented audit completes. Missing reports stay explicitly pending.
This is an evidence index, not a publication gate or independent geometry audit.
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from datetime import datetime, timezone
import hashlib
import json
import math
from pathlib import Path
import re

ROOT = Path(__file__).resolve().parents[1]
WINDOWS = [("map_turn_around.mp4", 51.5966666667),
           ("map_turn_around.mp4", 154.19), ("map_tv.mp4", 7.4033333333)]


class JsonSnapshot:
    def __init__(self):
        self.inputs = {}

    def read(self, path):
        path = Path(path).resolve()
        if not path.exists():
            self.inputs[str(path)] = {"status": "missing"}
            return None
        before = path.stat()
        data = path.read_bytes()
        after = path.stat()
        if (before.st_size, before.st_mtime_ns) != (after.st_size, after.st_mtime_ns):
            raise ValueError(f"JSON changed during read: {path}")
        parsed = json.loads(data.decode("utf-8-sig"))
        self.inputs[str(path)] = {"status": "read", "sha256": hashlib.sha256(data).hexdigest(),
                                  "bytes": len(data)}
        return parsed

    def sha(self, path):
        return self.inputs.get(str(Path(path).resolve()), {}).get("sha256")


def solver_summary(report):
    if report is None or "solver" not in report:
        return {"status": "not_reported", "converged": None}
    solver = report["solver"]
    termination = str(solver.get("termination_type", "unknown"))
    return {"status": "reported", "termination_type": termination,
            "converged": termination.rsplit(".", 1)[-1] == "CONVERGENCE",
            "is_solution_usable": solver.get("is_solution_usable"),
            "brief_report": solver.get("brief_report"), "phase": report.get("phase")}


def observed_pairs(graph):
    nodes = {n["id"]: n for n in graph["nodes"]}
    groups = defaultdict(set)
    for edge in graph["edges"]:
        if edge["kind"] == "observed":
            groups[edge.get("observed_edge_id", edge["id"])].update((edge["source"], edge["target"]))
    pairs = {}
    for group, ids in groups.items():
        original = [nodes[i]["name"] for i in ids if "name" in nodes[i]]
        if len(original) != 2:
            raise ValueError(f"Cannot resolve observed edge group {group}: {original}")
        pairs[frozenset(original)] = group
    breaks = defaultdict(list)
    for item in graph["breaks"]:
        if item.get("source") in nodes and item.get("target") in nodes:
            a, b = nodes[item["source"]], nodes[item["target"]]
            if "name" in a and "name" in b:
                breaks[frozenset((a["name"], b["name"]))].append(item)
    return pairs, breaks


def window_context(audit, graph=None):
    pairs, breaks = observed_pairs(graph) if graph else ({}, {})
    output = []
    for source, start in WINDOWS:
        segments = audit["sources"][source]["segments"]
        found = [i for i, s in enumerate(segments) if abs(s["time_a"] - start) < 1e-5]
        if len(found) != 1:
            output.append({"source": source, "original_start_s": start,
                           "status": "exact_original_segment_missing"})
            continue
        i = found[0]
        rows = []
        for j in range(max(0, i - 1), min(len(segments), i + 2)):
            row = dict(segments[j])
            row["relative_edge"] = ("previous" if j < i else "original" if j == i else "next")
            key = frozenset((row["a"], row["b"]))
            row["observed_graph_edge_retained"] = key in pairs if graph else None
            row["graph_breaks"] = breaks.get(key, []) if graph else None
            rows.append(row)
        output.append({"source": source, "original_start_s": start,
                       "status": "reported", "edges": rows})
    return output


def verify_audit_binding(marker, audit):
    if audit["inputs"]["model_file_sha256"] != marker["model_sha256"]:
        raise ValueError("Audit and completion marker declare different model hashes")
    for key in ("registered", "landmarks"):
        if audit[key] != marker[key]:
            raise ValueError(f"Audit/marker {key} mismatch")
    if not math.isclose(audit["mean_reprojection_px"], marker["mean_reprojection_px"], abs_tol=1e-8):
        raise ValueError("Audit/marker reprojection mismatch")
    if audit["inputs"]["manifest_sha256"] != marker["frames_sha256"]:
        raise ValueError("Audit/marker sampled manifest mismatch")


def verify_graph_binding(graph, diagnostic, audit):
    for key, actual in (("node_count", len(graph["nodes"])), ("edge_count", len(graph["edges"])),
                        ("component_count", graph["component_count"])):
        if diagnostic[key] != actual:
            raise ValueError(f"Display graph/diagnostic {key} mismatch")
    expected = {p["name"]: p["xy"] for s in audit["sources"].values() for p in s["poses"]}
    actual = {n["name"]: n["xy"] for n in graph["nodes"] if "name" in n}
    if set(expected) != set(actual) or any(math.dist(expected[n], actual[n]) > 1e-8 for n in expected):
        raise ValueError("Display graph original nodes differ from audited projections")


def summarize(snapshot, spec):
    marker = snapshot.read(spec["marker"])
    row = {"id": spec["id"], "completion_report": str(spec["marker"]),
           "status": "pending_completion", "runtime_published_by_this_tool": False}
    if marker is None:
        return row
    failed = marker.get("phase", "").endswith("_failed") or marker.get("numerically_valid") is False
    if not marker.get("phase", "").endswith(("_complete", "_failed")):
        row["reported_phase"] = marker.get("phase")
        return row
    training = marker["training_sources"]
    sampled = sum(s["sampled"] for s in training)
    registered = marker["registered"]
    if registered != sum(s["registered"] for s in training) or not 0 <= registered <= sampled:
        raise ValueError("Inconsistent sampled/registered source totals")
    heldout = marker.get("held_out_sources", [])
    if set(heldout) & {s["file"] for s in training}:
        raise ValueError("A source is both training and held out")
    trajectory = marker["trajectory"]
    row.update(status="failed_report_available" if failed else "completion_report_available", phase=marker["phase"], sampled=sampled,
               registered=registered, unknown_sample_count=sampled-registered,
               registration_fraction=registered/sampled, landmarks=marker["landmarks"],
               mean_reprojection_px=marker["mean_reprojection_px"],
               unknown_names=marker.get("unknown_names"),
               source_roles={s["file"]: "training" for s in training} | {s: "held_out_not_evaluated_here" for s in heldout},
               training_source_count=len(training), held_out_sources=heldout,
               severe_jump_count=trajectory["severe_jump_count"],
               usable_continuity=trajectory["usable_continuity"],
               source_summary=[dict(s, unknown=s["sampled"]-s["registered"],
                                    severe_jump_count=trajectory["per_source"][s["file"]].get("severe_jump_count"),
                                    severe_jump_start_times_s=trajectory["per_source"][s["file"]].get("severe_jump_start_times_s"),
                                    block_scale_warning=trajectory["per_source"][s["file"]].get("block_scale_warning")) for s in training],
               manifest_hash=marker.get("manifest_hash"), model_hashes_declared=marker["model_sha256"],
               final_stage_solver=solver_summary(marker),
               final_stage_bundle_adjustment_done=marker.get("bundle_adjustment_done"),
               numerically_valid=marker.get("numerically_valid"),
               candidate_assessment=("rejected_numeric_failure" if failed else
                                     "rejected_training_continuity" if not trajectory["usable_continuity"] else
                                     "training_continuity_passed_requires_full_gate"),
               statistics_from_numerically_valid_checkpoint=not failed,
               registered_count_interpretation=("Recorded image poses in a numerically failed model; not usable pose count" if failed else "Registered sampled mapping images, not independently validated accurate poses"),
               temporal_counts_usable_for_comparison=not failed,
               elapsed_s=marker.get("elapsed_s", marker.get("solver", {}).get("elapsed_s")),
               unknown_count_definition="Sampled mapping images without registered poses; not online query availability")
    provenance = snapshot.read(Path(spec["marker"]).parent / "provenance.json")
    if provenance:
        row["solver_budget_seconds"] = provenance.get("solver_seconds")
        if row["solver_budget_seconds"] is None:
            match = re.search(r"max_solver_time_in_seconds\s*=\s*([0-9.]+)", provenance.get("native_options_text", ""))
            row["solver_budget_seconds"] = float(match[1]) if match else None
    row["per_recording_intrinsics"] = marker.get("per_recording_intrinsics", False)
    row["physical_calibration_verified"] = marker.get("physical_calibration_verified", False)
    if spec.get("parent_solver"):
        parent = snapshot.read(spec["parent_solver"])
        bindings = (provenance or {}).get("input_file_sha256", {})
        match = [sha for p, sha in bindings.items() if Path(p).resolve() == Path(spec["parent_solver"]).resolve()]
        if parent is not None and match != [snapshot.sha(spec["parent_solver"])]:
            raise ValueError("Parent solver is not hash-bound by reregistration provenance")
        row["parent_bundle_adjustment_solver"] = solver_summary(parent)
        row["parent_bundle_adjustment_report"] = str(spec["parent_solver"])
    if failed:
        row["independent_audit_status"] = "not_treated_as_valid_due_to_numeric_failure"
        return row
    audit = snapshot.read(spec["audit"])
    row["independent_audit_status"] = "pending" if audit is None else "available"
    if audit is None:
        return row
    verify_audit_binding(marker, audit)
    flag_counts = Counter(flag for s in audit["sources"].values() for edge in s["segments"] for flag in edge["flags"])
    row["temporal_segment_flag_counts"] = dict(flag_counts)
    row["original_windows"] = window_context(audit)
    if not spec.get("network"):
        return row
    network_dir = Path(spec["network"])
    diagnostic = snapshot.read(network_dir / "diagnostic.json")
    if diagnostic is None:
        row["network_status"] = "pending"
        return row
    if diagnostic["inputs"]["model_file_sha256"] != marker["model_sha256"]:
        raise ValueError("Network diagnostic refers to a different model")
    if diagnostic["inputs"]["audit_sha256"] != snapshot.sha(spec["audit"]):
        raise ValueError("Network diagnostic refers to a different audit")
    graph = snapshot.read(network_dir / "diagnostic_graph.json")
    if graph is None:
        row["network_status"] = "display_graph_missing"
        return row
    verify_graph_binding(graph, diagnostic, audit)
    row["network_status"] = "diagnostic_only"
    row["graph"] = {k: diagnostic.get(k) for k in ("component_count", "node_count", "edge_count", "break_counts", "geometry_gate_passed", "requested_A_to_B_candidate_reachable", "candidate_route_contains_flagged_geometry", "navigation_enabled", "diagnostic_only")}
    row["original_windows"] = window_context(audit, graph)
    evidence = snapshot.read(network_dir / "remaining_connectivity_evidence.json")
    if evidence:
        row["remaining_connectivity_evidence"] = evidence
    return row


def markdown(report):
    lines = ["候选比较：仅汇总已保存 JSON，不重新加载或验证模型。", "",
             "| 候选 | 训练源 | 注册记录 / 采样 | unknown | 地标 | 平均重投影 px | severe | BA 终止 | 判定 |",
             "|---|---:|---:|---:|---:|---:|---:|---|---|"]
    for row in report["candidates"]:
        if row["status"] == "pending_completion":
            lines.append(f'| {row["id"]} | 待补 | — | — | — | — | — | — | — |')
            continue
        solver = row.get("parent_bundle_adjustment_solver", row["final_stage_solver"])
        term = solver.get("termination_type", "unknown").rsplit(".", 1)[-1]
        verdict = '数值失败，不可用' if row['status']=='failed_report_available' else ('全源门槛通过，选作导出' if row['id']=='reregistered_initial' else '连续性未通过')
        error = f'{row["mean_reprojection_px"]:.6g}'
        if row['status']=='failed_report_available':
            error += '（invalid）'
        lines.append(f'| {row["id"]} | {row["training_source_count"]} | {row["registered"]}/{row["sampled"]} | {row["unknown_sample_count"]} | {row["landmarks"]} | {error} | {row["severe_jump_count"]} | {term} | {verdict} |')
    common = report["common_training_source_registration"]
    lines += ["", "共同训练源口径（排除仅 old17 使用的 video7；排除数值失败的模型）：" + "；".join(
        f'{r["id"]} {r["registered"]}/{r["sampled"]}，unknown={r["unknown"]}' for r in common["candidates"]) +
        "。整体 unknown 数减少包含移除留出源的影响，不能据此认定注册改善。", "",
        "选择记录：准备导出 reregistered_initial，依据为训练 16 源的全源 hard gates 通过、数值有效且 severe=0；其他候选因连续性或数值检查未通过而不选。选择时尚未查看 video7 的真实回放结果，没有按留出测试表现挑候选。本工具只记录该决定，不执行导出。", "",
        "old17 将 video7 用于建图；其余 16 源候选将 video7 留出。注册占比与重投影残差均不是准确率；不同重建的任意地图尺度不能直接比较米制位移。", "",
        "pcg_dense_initial：600 s 求解预算，总阶段 650.39 s，16 iterations 后 NO_CONVERGENCE，仍有 turn51 两处严重边。group_focal_initial 的 focal-only 求解 CONVERGENCE，数值有效，但相机位姿固定、两处几何告警保留；这不代表物理标定已验证。group_joint_initial 为显式 failed marker，均值 7.316409e148 px；其 1 severe 和 4880 个注册记录不能解释成几何改善或可用定位。", "",
        "reregistered 最后阶段没有新 BA；表中 BA 状态来自哈希绑定的上游 joint 阶段。NO_CONVERGENCE、is_solution_usable 与最终几何有效性是不同字段。", "",
        "初始候选原严重窗口及相邻边：", ""]
    initial = next(r for r in report["candidates"] if r["id"] == "reregistered_initial")
    for window in initial.get("original_windows", []):
        for edge in window.get("edges", []):
            reasons = [b["reason"] for b in edge.get("graph_breaks") or []]
            lines.append(f'- {window["source"]} {edge["time_a"]:.4f}→{edge["time_b"]:.4f}s ({edge["relative_edge"]})：3D flags={edge["flags"]}；图边保留={edge["observed_graph_edge_retained"]}；切边原因={reasons}。')
    lines += ["", "source severe=0 不代表每条局部边通过或全图连通。原 turn51 窗口须连同下一条边评估；JSON 保留全部邻边和现有图切边证据。"]
    if report.get("initial_five_route_role_control"):
        control = report["initial_five_route_role_control"]
        lines += ["", f'独立的初始图删源对照：16 源仍全部参与建图；仅 route_sample1–5 作为道路、其余 11 源用于定位，所得道路子图 {control["component_count"]} 组件、A→B可达={control["primary_AB"]["reachable"]}。这是素材角色选择，不是修复 turn51 几何断边。']
    lines += ["", "Augmented 的独立 audit/graph 缺失时仅列求解器已保存统计，不视为已通过复核。本工具不发布地图、不修改默认地图、不测米制或朝向准确率。", ""]
    return "\n".join(lines)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--augmented-audit", type=Path, default=ROOT / "results/repair_20261204/augmented_candidate_network/audit.json")
    parser.add_argument("--augmented-network", type=Path, default=ROOT / "results/repair_20261204/augmented_candidate_network")
    parser.add_argument("--output", type=Path, default=ROOT / "results/repair_20261204/candidate_comparison.json")
    args = parser.parse_args()
    base = ROOT / ".cache/holdout_video7_20261204/candidates"
    specs = [dict(id="old17_control", marker=ROOT / ".cache/all_videos_20261203/candidates/global_pcg_dense_converged/refinement.json", audit=ROOT / "results/all_videos_20261203/global_pcg_dense_converged/audit.json", network=ROOT / "results/all_videos_20261203/final_candidate_network")]
    for suffix in ("initial", "augmented"):
        network = ROOT / "results/repair_20261204/initial_candidate_network" if suffix == "initial" else args.augmented_network
        specs.append(dict(id="reregistered_"+suffix, marker=base / ("reregistered_"+suffix) / "reregistration.json", parent_solver=base / ("pcg_joint_"+suffix) / "refinement.json", audit=network / "audit.json" if suffix == "initial" else args.augmented_audit, network=network))
    for ident, marker in (("pcg_dense_initial", "refinement.json"),
                          ("group_focal_initial", "group_intrinsics.json"),
                          ("group_joint_initial", "group_intrinsics_failed.json")):
        specs.append(dict(id=ident, marker=base/ident/marker,
                          audit=ROOT/"results/repair_20261204"/(ident+"_audit")/"audit.json"))
    snapshot = JsonSnapshot()
    rows = [summarize(snapshot, spec) for spec in specs]
    completed = [r for r in rows if r["status"] == "completion_report_available"]
    common_sources = set.intersection(*[{s["file"] for s in r["source_summary"]} for r in completed]) if completed else set()
    common_registration = {"sources": sorted(common_sources), "candidates": []}
    for row in completed:
        subset = [s for s in row["source_summary"] if s["file"] in common_sources]
        common_registration["candidates"].append({"id": row["id"],
            "sampled": sum(s["sampled"] for s in subset), "registered": sum(s["registered"] for s in subset),
            "unknown": sum(s["unknown"] for s in subset)})
    control_path = ROOT / "results/repair_20261204/five_route_source_control/summary.json"
    control = snapshot.read(control_path)
    role_control = None
    if control:
        graph_path = ROOT / "results/repair_20261204/initial_candidate_network/diagnostic_graph.json"
        if control["input_graph_sha256"] != snapshot.sha(graph_path):
            raise ValueError("Five-route control is not bound to summarized initial graph")
        role_control = {k: control[k] for k in ("diagnostic_only", "navigation_enabled", "method", "input_graph_sha256", "training_source_count", "route_sources", "localization_only_sources_in_this_control", "route_sampled", "route_registered", "component_count", "original_config_unchanged", "all_continuous_walk_endpoints_reach_B", "limitations")}
        role_control["primary_AB"] = {k: control["primary_AB"].get(k) for k in ("start", "goal", "reachable", "reason", "cost")}
    selected = next(r for r in rows if r['id']=='reregistered_initial')
    if not (selected.get('numerically_valid') is True and selected.get('severe_jump_count')==0
            and selected.get('graph', {}).get('geometry_gate_passed') is True):
        raise ValueError('Declared selection is no longer supported by its training geometry reports')
    selected['candidate_assessment']='selected_for_export_by_training_geometry_gates'
    selection = dict(candidate='reregistered_initial', status='chosen_for_export_not_exported_by_this_tool',
        decision_basis='All-source training geometry hard gates, numerical validity, source coverage and unchanged continuity rules',
        full_source_geometry_gate_passed=selected['graph']['geometry_gate_passed'],
        video7_replay_results_seen_at_selection=False, heldout_results_used_for_selection=False,
        decision_record='Root-authorized selection before running the true video7 replay; this script does not inspect replay results',
        unresolved_local_graph_cuts_preserved=True, other_candidates_accepted=False)
    report = {"schema": "candidate_comparison_v1", "created_utc": datetime.now(timezone.utc).isoformat(),
              "method": "Read-only JSON summary; input JSON SHA captured and declared audit/marker identities cross-checked. Binary model hashes are not recomputed here.",
              "limitations": ["No ground truth, metric accuracy, online availability or causal replay is measured.", "Unknown means unregistered sampled mapping frames; sampled keyframes are not all input video frames.", "Different model gauges make raw distance/velocity values incomparable across candidates.", "16-source geometry excludes video7; historical experiment/candidate-cache selection is not a never-seen blind-test claim.", "Graph summaries are diagnostic reachability, not physical free-space or publication acceptance."],
              "candidates": rows, "selection": selection,
              "common_training_source_registration": common_registration,
              "initial_five_route_role_control": role_control,
              "input_json_snapshots": snapshot.inputs,
              "navigation_enabled_by_this_tool": False, "default_map_modified": False}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, ensure_ascii=False, indent=2)+"\n", encoding="utf-8")
    args.output.with_suffix(".md").write_text(markdown(report), encoding="utf-8")
    print(json.dumps({"output": str(args.output), "rows": [{k:r.get(k) for k in ("id", "status", "registered", "unknown_sample_count", "landmarks", "mean_reprojection_px", "severe_jump_count", "independent_audit_status")} for r in rows]}, ensure_ascii=False))


if __name__ == "__main__":
    main()
