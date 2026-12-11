"""Compare frozen replay reports without loading video, models, or map banks.

Guide coverage is a conservative input-PTS support measure, NOT wall-clock UI
availability or navigation accuracy. Unreceived source frames remain unobserved.
"""
import argparse
from collections import Counter
import csv
import json
import math
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))
import evaluate_holdout_replay_20261204 as evaluation


def guide_coverage(rows, events, duration, cap):
    if not rows or not 0 < cap <= .1 or not math.isfinite(duration) or duration <= 0:
        raise ValueError('Require positive duration and bounded sample support')
    times = [float(r['time']) for r in rows]
    if (any(not math.isfinite(t) or t < 0 or t >= duration for t in times)
            or any(b <= a for a, b in zip(times, times[1:]))
            or any(int(r['frame']) != i for i, r in enumerate(rows))):
        raise ValueError('Require complete, ordered input-frame PTS')
    selected, last = {}, -1
    for event in events:
        if event.get('event') != 'pose':
            continue
        i = int(event['frame'])
        state = event.get('guide', {}).get('state')
        if (not last < i < len(rows) or abs(float(event['time'])-times[i]) > 1e-5
                or not isinstance(state, str) or not state or state == 'unobserved'):
            raise ValueError('Invalid, duplicate, or unlabelled selected guide event')
        selected[i], last = state, i
    states = sorted(set(selected.values()) | {'unobserved'})
    intervals = [(0., times[0], 'unobserved')] if times[0] else []
    for i, t in enumerate(times):
        end = times[i+1] if i+1 < len(times) else duration
        supported_end = min(end, t+cap) if i in selected else t
        if supported_end > t:
            intervals.append((t, supported_end, selected[i]))
        if end > supported_end:
            intervals.append((supported_end, end, 'unobserved'))
    def seconds(a, b):
        return {s: sum(max(0., min(y, b)-max(x, a)) for x, y, c in intervals if c == s) for s in states}
    totals = seconds(0., duration)
    if not math.isclose(sum(totals.values()), duration, abs_tol=1e-8):
        raise ValueError('Guide intervals do not partition the input duration')
    blocks = []
    for a in range(0, math.ceil(duration), 10):
        b = min(a+10., duration)
        values = seconds(a, b)
        blocks.append(dict(start_s=a, end_s=b, coverage_seconds=values,
                           coverage_percent={s: 100*v/(b-a) for s, v in values.items()}))
    return dict(coverage_seconds=totals, coverage_percent={s: 100*v/duration for s, v in totals.items()},
                event_counts=dict(Counter(selected.values())), selected_frames=len(selected),
                input_frames=len(rows), observed_source_time_s=duration-totals['unobserved'],
                support_cap_s=cap, blocks_10s=blocks,
                policy='Only each selected source frame own [PTS,next input PTS) interval, capped at 1.5 frame periods and 100ms; no carry across missing/coalesced frames. Leading and unsupported time are unobserved.',
                interpretation='Restricted source-time coverage of delivered guide states, not navigation success, wall-clock display continuity, or accuracy.')


def read_run(directory):
    directory = Path(directory)
    report_path = directory/'evaluation.json'
    report = evaluation.load(report_path)
    paths = dict(csv=directory/'server_run/results.csv', events=directory/'received_events.jsonl',
                 tracker_summary=directory/'server_run/results.json')
    for key, path in paths.items():
        if evaluation.digest(path) != report['artifacts'][key]['sha256']:
            raise ValueError(f'Frozen evaluation artifact changed: {key}')
    if report['provenance'].get('server_session', {}).get('verified') is not True:
        raise ValueError('Replay lacks a verified server session')
    rows = list(csv.DictReader(paths['csv'].open(encoding='utf-8-sig', newline='')))
    events = [json.loads(line) for line in paths['events'].read_text(encoding='utf-8').splitlines() if line.strip()]
    computed = evaluation.summarize_rows(rows, duration_s=report['duration_s'], input_frames=len(rows),
                tracker_summary=evaluation.load(paths['tracker_summary']), events=events,
                nominal_fps=report['sampling']['nominal_average_fps'])
    for key in ('frame_counts', 'coverage_percent', 'longest_no_position', 'rates_hz', 'http_receipt'):
        if computed[key] != report[key]:
            raise ValueError(f'Frozen evaluation disagrees with raw measurements: {key}')
    cap = computed['sampling']['support_cap_s']
    result = {k: computed[k] for k in ('duration_s', 'frame_counts', 'coverage_percent', 'blocks_10s',
                                        'longest_no_position', 'rates_hz', 'http_receipt')}
    result.update(label=directory.name, evaluation=evaluation.artifact(report_path),
                  raw_artifacts={k: evaluation.artifact(v) for k, v in paths.items()},
                  provenance=report['provenance'],
                  delivered_guide_source_time=guide_coverage(rows, events, report['duration_s'], cap))
    return result


def bind_derivation(path, baseline, candidate):
    record = evaluation.load(path)
    if record.get('phase') != 'route_role_derivation_complete':
        raise ValueError('Road role derivation is not completed')
    parent = {Path(k).as_posix(): v for k, v in record['parent_file_sha256'].items()}
    child = {k.replace('\\', '/'): v for k, v in record['runtime_file_sha256'].items()}
    before, after = baseline['provenance'], candidate['provenance']
    for key, rel in (('runtime_frozen', 'frozen.json'), ('runtime_coordinates', 'coordinates.json'),
                     ('query_camera', 'query_camera.json'), ('runtime_route_graph', 'route_graph.json')):
        if (parent.get((Path(record['parent_runtime'])/rel).as_posix()) != before[key]['sha256']
                or child[rel] != after[key]['sha256']):
            raise ValueError(f'Derivation is not bound to these replay runtimes: {key}')
    if (before['query_video']['sha256'] != after['query_video']['sha256']
            or before['training_manifest_hash'] != after['training_manifest_hash']
            or before['query_camera']['sha256'] != after['query_camera']['sha256']):
        raise ValueError('Replays differ in query, training data, or query calibration')
    for rel, sha in record['unchanged_runtime_payload_sha256'].items():
        if (parent.get((Path(record['parent_runtime'])/rel).as_posix()) != sha
                or child[rel.replace('\\', '/')] != sha):
            raise ValueError(f'Runtime payload equality evidence disagrees: {rel}')
    for rel, sha in record['unchanged_sift_payload_sha256'].items():
        if (parent.get((Path(record['parent_runtime'])/'sift'/rel).as_posix()) != sha
                or child['sift/'+rel] != sha):
            raise ValueError(f'SIFT equality evidence disagrees: {rel}')
    if any(record.get(k) is not True for k in ('no_geometry_reconstruction', 'no_feature_extraction', 'no_index_tree_rebuild')):
        raise ValueError('Derivation cannot substantiate unchanged localization geometry/features')
    return dict(derivation_completion=evaluation.artifact(path),
                unchanged_runtime_payload_sha256=record['unchanged_runtime_payload_sha256'],
                unchanged_sift_payload_sha256=record['unchanged_sift_payload_sha256'],
                unchanged_supplemental_npy_member_sha256=record['unchanged_supplemental_npy_member_sha256'],
                scope='Recorded publication byte/member equality, bound to both replay frozen/graph/prior identities. Large model/index files are not rehashed by this lightweight report.',
                localization_geometry_features_query_prior_unchanged=True,
                causal_localization_improvement_from_road_roles_established=False)


def markdown(report):
    a, b = report['baseline'], report['candidate']
    def vals(fn, digits=3):
        return ' | '.join(f'{fn(run):.{digits}f}' for run in (a, b))
    lines = ['# Frozen replay comparison', '', f'| Measure | {a["label"]} | {b["label"]} |', '|---|---:|---:|']
    for label, key in (('Position + heading, input time %', 'position_and_heading'),
                       ('Heading only, input time %', 'heading_only'), ('Unknown, input time %', 'unknown')):
        lines.append('| '+label+' | '+vals(lambda r: r['coverage_percent'][key])+' |')
    lines += ['| Longest no-position interval, s | '+vals(lambda r:r['longest_no_position']['duration_s'])+' |',
              '| Input frames/source second | '+vals(lambda r:r['rates_hz']['input_frames_per_source_second'])+' |',
              '| Processed updates/tracker wall second | '+vals(lambda r:r['rates_hz']['processed_updates_per_tracker_wall_second'])+' |',
              '| HTTP delivered updates/wall second | '+vals(lambda r:r['http_receipt']['pose_updates_per_wall_second'])+' |',
              '| Source-clock to HTTP receipt p95, ms | '+vals(lambda r:r['http_receipt']['source_clock_to_receipt_ms']['p95'],2)+' |',
              '| Delivered / processed | '+' | '.join(f'{r["http_receipt"]["pose_updates"]} / {r["frame_counts"]["processed"]}' for r in (a,b))+' |',
              '| Coalesced updates | '+' | '.join(str(r['http_receipt']['server_delivery']['coalesced_pose_updates']) for r in (a,b))+' |', '',
              'Both use identical localization geometry, SIFT/ORB payloads and query prior, as recorded in the bound derivation. The position-availability difference may reflect real-time asynchronous scheduling; these two runs do not establish a causal localization improvement from road coverage.', '',
              '| Delivered guide state, restricted input time % | Baseline | Candidate |', '|---|---:|---:|']
    states = sorted(set(a['delivered_guide_source_time']['coverage_percent']) | set(b['delivered_guide_source_time']['coverage_percent']))
    for state in states:
        lines.append('| '+state+' | '+vals(lambda r:r['delivered_guide_source_time']['coverage_percent'].get(state,0))+' |')
    lines += ['', 'Each selected event supports only its own input frame interval, capped at 1.5 frame periods. Missing/coalesced frames are unobserved, not carried-forward guidance. This table is neither navigation success nor wall-clock UI availability; unequal delivery prevents a direct success-rate comparison.', '',
              'The recorded 15-road graph has '+str(report['network']['component_count'])+' connected component(s); A-to-B reachable='+str(report['network']['AB']['reachable'])+'; all '+str(report['network']['continuous_segments'])+' continuous-segment endpoints reach B='+str(report['network']['all_continuous_segment_endpoints_reach_B'])+'. These are model graph checks, not proof of real-world navigability. The following implausible-step cuts remain:', '']
    for edge in report['network']['remaining_speed_cuts']:
        lines.append(f'- {edge["source_video"]}: {edge["time_a"]:.6f}–{edge["time_b"]:.6f} s.')
    lines += ['', 'Map units are arbitrary. No ground-truth position/heading accuracy was measured. Performance v2 is pending and is not filled in this report.']
    return '\n'.join(lines)+'\n'


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--baseline', type=Path, required=True)
    parser.add_argument('--candidate', type=Path, required=True)
    parser.add_argument('--derivation', type=Path, required=True)
    parser.add_argument('--network-check', type=Path, required=True)
    parser.add_argument('--network-comparison', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists() or args.output.with_suffix('.md').exists():
        raise FileExistsError('Comparison output exists; preserve frozen results')
    before, after = read_run(args.baseline), read_run(args.candidate)
    payload = bind_derivation(args.derivation, before, after)
    network, comparison = evaluation.load(args.network_check), evaluation.load(args.network_comparison)
    if (network['frozen_sha256'] != after['provenance']['runtime_frozen']['sha256']
            or network['coordinates_sha256'] != after['provenance']['runtime_coordinates']['sha256']):
        raise ValueError('Network check is not bound to the candidate runtime')
    report = dict(baseline=before, candidate=after, unchanged_localization_payload=payload,
                  network=dict(evidence=evaluation.artifact(args.network_check),
                               comparison=evaluation.artifact(args.network_comparison),
                               component_count=network['component_count'],
                               AB=network['primary_AB'], continuous_segments=len(network['continuous_segments']),
                               all_continuous_segment_endpoints_reach_B=network['all_continuous_segment_endpoints_reach_B'],
                               any_path_contains_unknown_bridge=network['any_path_contains_unknown_bridge'],
                               remaining_speed_cuts=comparison['speed_breaks']),
                  performance_v2='pending; no measurements inferred',
                  metric_accuracy_measured=False, navigation_success_rate_measured=False,
                  comparison_scope='Frozen same-query causal replay availability/delivery; asynchronous timing confounds localization-rate differences. Guide state support does not establish navigation success.')
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, ensure_ascii=False, indent=2)+'\n', encoding='utf-8')
    args.output.with_suffix('.md').write_text(markdown(report), encoding='utf-8')
    print(json.dumps(dict(output=str(args.output), candidate_guide=after['delivered_guide_source_time']['coverage_percent']), indent=2))


if __name__ == '__main__':
    main()
