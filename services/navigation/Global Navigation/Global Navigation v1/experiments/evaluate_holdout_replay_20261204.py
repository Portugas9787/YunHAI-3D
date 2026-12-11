"""Read-only availability report for a complete causal video7 replay.

Reads tracker CSV (including dropped frames), optional received SSE JSONL, and
provenance files. Never starts a tracker, decodes frames, or loads an SfM model.
Video headers provide the actual stream duration/frame count; CSV PTS provide
individual frame intervals. Availability is not geometric or metric accuracy.
"""
import argparse
import csv
import hashlib
import json
import math
from pathlib import Path
import statistics
import sys


KINDS = ('position_and_heading', 'heading_only', 'unknown')


def digest(path):
    with Path(path).open('rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()


def load(path):
    return json.loads(Path(path).read_text(encoding='utf-8-sig'))


def manifest_identity(inputs):
    identity = {k: inputs[k] for k in ('records', 'sources', 'held_out_sources', 'held_out_sha256', 'calibration')}
    return hashlib.sha256(json.dumps(identity, sort_keys=True, separators=(',', ':')).encode()).hexdigest()


def artifact(path):
    path = Path(path).resolve()
    return dict(path=str(path), sha256=digest(path), bytes=path.stat().st_size)


def source_hashes(records):
    result = {r['file']: r['sha256'] for r in records}
    if len(result) != len(records) or any(not isinstance(h, str) or len(h) != 64 for h in result.values()):
        raise ValueError('Training sources need unique names and SHA256 identities')
    return result


def normalized_prior(record):
    model = record.get('model')
    params = list(map(float, record['params']))
    width, height = record['width'], record['height']
    if (type(width) is not int or type(height) is not int or width <= 0 or height <= 0
            or width * 540 != height * 960 or not all(math.isfinite(x) for x in params)):
        raise ValueError('Invalid query camera canvas or parameters')
    if model in (0, 'SIMPLE_PINHOLE') and len(params) == 3:
        f, cx, cy = params
        params = [f, f, cx, cy]
    elif model not in (1, 'PINHOLE') or len(params) != 4:
        raise ValueError('Expected a supported pinhole prior')
    if min(params[:2]) <= 0:
        raise ValueError('Nonpositive focal prior')
    return [params[0]*960/width, params[1]*540/height, params[2]*960/width, params[3]*540/height]


def bind_sources(map_dir, inputs_path, video_path, prior_path=None):
    """Bind supplied artifacts; this does not independently audit GP/BA lineage."""
    map_dir, inputs_path, video_path = map(Path, (map_dir, inputs_path, video_path))
    prior_path = Path(prior_path) if prior_path is not None else map_dir / 'query_camera.json'
    inputs, frozen, prior = load(inputs_path), load(map_dir / 'frozen.json'), load(prior_path)
    query_sha = digest(video_path)
    training = inputs['sources']
    if inputs['manifest_hash'] != manifest_identity(inputs):
        raise ValueError('Training manifest identity does not match records/calibration/sources')
    if (len(training) != 16 or len(set(training.values())) != 16
            or source_hashes(inputs['training_sources']) != training
            or source_hashes(frozen['training_sources']) != training):
        raise ValueError('Runtime frozen sources must exactly match the 16 training sources')
    if (video_path.name != 'video7.mp4' or inputs['held_out_sources'] != ['video7.mp4']
            or inputs['held_out_sha256'] != {'video7.mp4': query_sha}
            or video_path.name in training or query_sha in training.values()
            or {r['source'] for r in inputs['records']} != set(training)):
        raise ValueError('The query is not the declared excluded video7 source')
    if any(inputs.get(k) is not False for k in
           ('initialized_from_existing_model', 'inherited_xyz', 'inherited_camera_poses')):
        raise ValueError('Strict holdout requires training-only initialization without inherited poses/XYZ')
    calibration = inputs['calibration']
    declared = source_hashes(calibration['declared_sources'])
    if not declared or any(training.get(k) != v for k, v in declared.items()):
        raise ValueError('Calibration provenance contains data outside training sources')
    expected, actual = normalized_prior(calibration), normalized_prior(prior)
    if any(not math.isclose(a, b, rel_tol=1e-12, abs_tol=1e-9) for a, b in zip(expected, actual)):
        raise ValueError('Query prior differs from the declared training-only pre-video7 prior')
    return dict(training_source_count=16, training_sources=inputs['training_sources'],
                training_manifest=artifact(inputs_path), training_manifest_hash=inputs['manifest_hash'],
                runtime_frozen=artifact(map_dir / 'frozen.json'), query_video=artifact(video_path),
                runtime_coordinates=(artifact(map_dir / 'coordinates.json')
                                     if (map_dir / 'coordinates.json').is_file() else None),
                runtime_route_graph=(artifact(map_dir / 'route_graph.json')
                                     if (map_dir / 'route_graph.json').is_file() else None),
                query_camera=artifact(prior_path), query_camera_normalized_fx_fy_cx_cy=actual,
                query_camera_provenance=prior.get('provenance'),
                calibration_camera_sha256=calibration['sha256'],
                calibration_provenance_sha256=calibration['provenance_sha256'],
                query_in_training_hashes=False, initialized_from_existing_model=False,
                metric_pose_accuracy_measured=False,
                scope='Artifact/source isolation check; GP/BA and publication lineage need their separate audits.',
                qualification='video7 was used in historical experiments; this is geometry leave-one-video-out, not a never-seen blind benchmark.')


def bind_server_session(snapshot, map_dir, prior_path=None):
    """Compare /session to current files without loading image banks or a model."""
    app = Path(__file__).resolve().parents[1] / 'app'
    sys.path.insert(0, str(app))
    from phone_pair_tools.map_store import read_map
    from phone_pair_tools.navigation_session import session_key
    expected = session_key(read_map(map_dir), app / 'server.py', query_calibration=prior_path)
    if load(snapshot).get('key') != expected:
        raise ValueError('Server session fingerprint differs from the supplied runtime/prior/code')
    return dict(verified=True, key=expected, snapshot=artifact(snapshot),
                scope='Running server map/prior/code identity; source clip separately checked by replay source and hash.')


def number(value, label):
    try:
        value = float(value)
    except (ValueError, TypeError) as exc:
        raise ValueError(f'Invalid {label}') from exc
    if not math.isfinite(value):
        raise ValueError(f'Nonfinite {label}')
    return value


def vector(row, prefix):
    result = [number(row.get(prefix+a), prefix+a) for a in 'xyz']
    if prefix != 'c' and sum(v*v for v in result) <= 1e-12:
        raise ValueError(f'Zero direction {prefix}')
    return result


def classify(row):
    valid = str(row.get('valid'))
    if valid not in ('0', '1'):
        raise ValueError('valid must be 0 or 1')
    if valid == '1':
        if row.get('status') == 'dropped':
            raise ValueError('Dropped frame cannot contain a valid pose')
        vector(row, 'c')
        vector(row, 'f')
        return KINDS[0]
    if any(row.get('heading_only_f'+a) not in (None, '') for a in 'xyz'):
        if row.get('status') == 'dropped':
            raise ValueError('Dropped frame cannot contain measured heading')
        vector(row, 'heading_only_f')
        return KINDS[1]
    return KINDS[2]


def distribution(values):
    values = sorted(values)
    def percentile(fraction):
        at = (len(values)-1)*fraction
        lo, hi = math.floor(at), math.ceil(at)
        return values[lo] + (values[hi]-values[lo])*(at-lo)
    return dict(count=len(values), **{name: percentile(p) if values else None
                for name, p in (('p50', .5), ('p95', .95), ('p99', .99), ('max', 1.))})


def intervals_where(intervals, kinds):
    result = []
    for a, b, kind in intervals:
        if kind not in kinds:
            continue
        if result and math.isclose(result[-1]['end_s'], a, abs_tol=1e-9):
            result[-1].update(end_s=b, duration_s=b-result[-1]['start_s'])
        else:
            result.append(dict(start_s=a, end_s=b, duration_s=b-a))
    return sorted(result, key=lambda r: -r['duration_s'])


def summarize_events(events, rows):
    if events is None:
        return None
    starts = [e for e in events if e.get('event') == 'start']
    ends = [e for e in events if e.get('event') == 'eof']
    if len(starts) != 1 or len(ends) != 1 or any(e.get('event') == 'error' for e in events):
        raise ValueError('Replay events require one start and successful EOF')
    if starts[0].get('source') != ends[0].get('source'):
        raise ValueError('Replay source changed between start and EOF')
    poses = [e for e in events if e.get('event') == 'pose']
    last_frame = -1
    for e in poses:
        frame = int(e['frame'])
        if not last_frame < frame < len(rows):
            raise ValueError('SSE poses must be an increasing subset of input frames')
        if (abs(number(e['time'], 'event time')-float(rows[frame]['time'])) > 1e-5
                or int(e['valid']) != int(rows[frame]['valid']) or rows[frame].get('status') == 'dropped'):
            raise ValueError('SSE event disagrees with the tracker CSV')
        last_frame = frame
    receipt_start = starts[0].get('probe_receipt', {}).get('elapsed_s')
    receipt_end = ends[0].get('probe_receipt', {}).get('elapsed_s')
    wall = None if receipt_start is None or receipt_end is None else float(receipt_end)-float(receipt_start)
    if wall is not None and (not math.isfinite(wall) or wall <= 0):
        raise ValueError('Invalid HTTP receipt wall duration')
    def delays(batch):
        return distribution([number(e['probe_receipt']['source_delay_ms'], 'HTTP delay') for e in batch
                             if e.get('probe_receipt', {}).get('source_delay_ms') is not None])
    return dict(source=starts[0].get('source'), pose_updates=len(poses),
                position_updates=sum(int(e['valid']) == 1 for e in poses),
                start_to_eof_receipt_wall_s=wall,
                pose_updates_per_wall_second=len(poses)/wall if wall else None,
                source_clock_to_receipt_ms=delays(poses),
                position_source_clock_to_receipt_ms=delays([e for e in poses if int(e['valid'])]),
                server_delivery=ends[0].get('server_delivery'),
                scope='Received events only; may be coalesced. Excludes browser decoding/rendering.',
                browser_display_fps_measured=False)


def summarize_rows(rows, *, duration_s, input_frames, tracker_summary=None, events=None, nominal_fps=None):
    duration = number(duration_s, 'video duration')
    if duration <= 0 or not rows or len(rows) != input_frames or input_frames <= 0:
        raise ValueError('Require complete input CSV and positive actual video duration/frame count')
    times, kinds = [], []
    for i, row in enumerate(rows):
        t = number(row['time'], 'PTS')
        if int(row['frame']) != i or t < 0 or t >= duration or (times and t <= times[-1]):
            raise ValueError('Input rows must cover every frame once with strictly increasing PTS')
        times.append(t)
        kinds.append(classify(row))
    median_period = statistics.median([b-a for a, b in zip(times, times[1:])]) if len(times) > 1 else None
    if nominal_fps is not None:
        nominal_fps = number(nominal_fps, 'nominal fps')
        if nominal_fps <= 0:
            raise ValueError('Nominal fps must be positive')
    period = 1/nominal_fps if nominal_fps else median_period
    support_cap = min(.1, 1.5*period) if period is not None else .1
    intervals, unobserved = [], []
    if times[0] > 0:
        intervals.append((0., times[0], 'unknown'))
        unobserved.append((0., times[0], 'unobserved'))
    for i, t in enumerate(times):
        end = times[i+1] if i+1 < len(times) else duration
        observed_end = t if rows[i].get('status') == 'dropped' else min(end, t+support_cap)
        if observed_end > t:
            intervals.append((t, observed_end, kinds[i]))
        if observed_end < end:
            intervals.append((observed_end, end, 'unknown'))
            unobserved.append((observed_end, end, 'unobserved'))
    coverage = {k: sum(b-a for a, b, c in intervals if c == k) for k in KINDS}
    counts = {k: kinds.count(k) for k in KINDS}
    dropped = sum(row.get('status') == 'dropped' for row in rows)
    processed = [r for r in rows if r.get('status') != 'dropped']
    good = [r for r, k in zip(rows, kinds) if k == KINDS[0]]
    latencies = {}
    for label, batch in (('processed', processed), ('position', good)):
        latencies[label] = {key: distribution([number(r[key], key) for r in batch if r.get(key) not in (None, '')])
                           for key in ('processing_ms', 'latency_ms', 'arrival_ms', 'queue_ms')}
    wall = None
    if tracker_summary is not None:
        for key, expected in dict(frames=len(rows), processed=len(processed), valid=len(good), dropped=dropped).items():
            if int(tracker_summary[key]) != expected:
                raise ValueError(f'Tracker summary disagrees with CSV: {key}')
        wall = number(tracker_summary['stream_wall_s'], 'tracker wall time')
        if wall <= 0:
            raise ValueError('Tracker wall time must be positive')
    gaps = intervals_where(intervals, ('heading_only', 'unknown'))
    unknown_gaps = intervals_where(intervals, ('unknown',))
    blocks = []
    for a in range(0, math.ceil(duration), 10):
        b = min(a+10., duration)
        seconds = {k: sum(max(0., min(y, b)-max(x, a)) for x, y, c in intervals if c == k) for k in KINDS}
        blocks.append(dict(start_s=a, end_s=b, coverage_seconds=seconds,
                           coverage_percent={k: 100*v/(b-a) for k, v in seconds.items()}))
    return dict(duration_s=duration, frame_counts=dict(total=len(rows), processed=len(processed), dropped=dropped, **counts),
                frame_percent={k: 100*v/len(rows) for k, v in counts.items()}, coverage_seconds=coverage,
                sampling=dict(nominal_average_fps=nominal_fps, median_pts_period_s=median_period,
                              support_cap_s=support_cap,
                              support_cap_policy='min(100ms, 1.5 times nominal frame period); fallback to median PTS period, then 100ms if a single sample.',
                              unobserved_s=sum(b-a for a, b, _ in unobserved),
                              unobserved_intervals=intervals_where(unobserved, ('unobserved',)),
                              unobserved_policy='Leading time, dropped frames, and time beyond each measured sample support cap are unknown; no carry-forward to a distant next sample.'),
                coverage_percent={k: 100*v/duration for k, v in coverage.items()}, blocks_10s=blocks,
                no_position_intervals=gaps, longest_no_position=gaps[0] if gaps else None,
                longest_unknown=unknown_gaps[0] if unknown_gaps else None,
                first_position_source_s=float(good[0]['time']) if good else None,
                first_position_available_source_clock_s=min((float(r['time'])+float(r['latency_ms'])/1000 for r in good
                                                            if r.get('latency_ms') not in (None, '')), default=None),
                tracker_wall_s=wall, latency_ms=latencies,
                rates_hz=dict(input_frames_per_source_second=len(rows)/duration,
                              processed_updates_per_source_second=len(processed)/duration,
                              position_updates_per_source_second=len(good)/duration,
                              processed_updates_per_tracker_wall_second=len(processed)/wall if wall else None,
                              position_updates_per_tracker_wall_second=len(good)/wall if wall else None),
                http_receipt=summarize_events(events, rows),
                interpretation='Output availability, not pose/navigation accuracy. Heading means a finite 3D direction, not measured yaw accuracy.',
                interval_convention='Use measured class only from PTS to min(next PTS, PTS+support cap, duration); remaining time is unknown. No interpolation or pose carry across missing frames.',
                timing_scope='Coverage is assigned by input PTS, not HTTP arrival/display time. latency_ms is source-clock to tracker completion; processing_ms excludes queue/decode wait.',
                metric_pose_accuracy_measured=False, browser_display_fps_measured=False)


def video_metadata(path):
    import av
    with av.open(str(path)) as container:
        stream = container.streams.video[0]
        if not stream.duration or not stream.frames:
            raise ValueError('Video headers need frame count and stream duration; do not guess a denominator')
        return dict(frames=int(stream.frames), duration_s=float(stream.duration*stream.time_base),
                    nominal_average_fps=float(stream.average_rate) if stream.average_rate else None,
                    width=stream.width, height=stream.height,
                    scope='Container video-stream metadata; no frame decoding or rendered-FPS measurement')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('csv', 'video', 'map', 'training-inputs', 'output'):
        parser.add_argument('--'+name, type=Path, required=True)
    for name in ('events', 'tracker-summary', 'probe-summary', 'query-calibration', 'server-session'):
        parser.add_argument('--'+name, type=Path)
    args = parser.parse_args()
    if args.output.exists():
        parser.error('Output already exists; choose a new report path to preserve evidence')
    binding = bind_sources(args.map, args.training_inputs, args.video, args.query_calibration)
    binding['server_session'] = (bind_server_session(args.server_session, args.map, args.query_calibration)
                                 if args.server_session else dict(verified=False,
                                     reason='No /session snapshot; supplied runtime hashes alone do not identify the running server.'))
    metadata = video_metadata(args.video)
    with args.csv.open(encoding='utf-8-sig', newline='') as f:
        rows = list(csv.DictReader(f))
    events = ([json.loads(line) for line in args.events.read_text(encoding='utf-8-sig').splitlines() if line.strip()]
              if args.events else None)
    summary_path = args.tracker_summary or args.csv.with_suffix('.json')
    tracker = load(summary_path)
    if tracker.get('source') != args.video.name:
        raise ValueError('Tracker source does not match query video')
    report = summarize_rows(rows, duration_s=metadata['duration_s'], input_frames=metadata['frames'],
                            tracker_summary=tracker, events=events, nominal_fps=metadata['nominal_average_fps'])
    if report['http_receipt'] and report['http_receipt']['source'] != args.video.name:
        raise ValueError('Event source does not match query video')
    files = dict(csv=artifact(args.csv), tracker_summary=artifact(summary_path), evaluator=artifact(Path(__file__)))
    if args.events:
        files['events'] = artifact(args.events)
    if args.probe_summary:
        probe = load(args.probe_summary)
        if probe.get('status') != 'ok' or probe.get('source') != args.video.name or probe.get('video_limit_s', 0) != 0:
            raise ValueError('Probe is incomplete, limited, or refers to another query')
        if probe.get('video_frames') != metadata['frames']:
            raise ValueError('Probe frame count differs from query metadata')
        files['probe_summary'] = artifact(args.probe_summary)
    report.update(provenance=binding, video_metadata=metadata, artifacts=files,
                  experiment='16-source training-only video7 causal replay; no metric ground truth')
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open('x', encoding='utf-8') as f:
        json.dump(report, f, ensure_ascii=False, indent=2, allow_nan=False)
    print(json.dumps(dict(output=str(args.output.resolve()), frames=report['frame_counts'],
                          coverage_percent=report['coverage_percent'], longest_no_position=report['longest_no_position']),
                     ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
