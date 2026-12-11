"""Run time-paced RGB localization, then audit navigation against its walked network."""
import argparse
from collections import Counter
import csv
import hashlib
import json
from pathlib import Path
import subprocess
import sys

import numpy as np

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT/'app'))
from phone_pair_tools.global_graph import plan_route
from phone_pair_tools.global_guidance import GlobalGuidance
from phone_pair_tools.map_store import read_map, resolve_video


def analyze(reference, output, video):
    layout = json.loads(reference.coordinates.read_bytes())
    graph = json.loads((reference.directory/'route_graph.json').read_bytes())
    basis, origin = np.asarray(layout['basis']), np.asarray(layout['origin'])
    with output.open(newline='', encoding='utf-8-sig') as handle:
        rows = list(csv.DictReader(handle))
    if not rows:
        raise ValueError('Tracker produced no input frames')
    guide = GlobalGuidance(graph)
    states, instructions, full, heading, drops = Counter(), Counter(), 0, 0, 0
    horizontal_heading = 0
    gaps, gap_start, longest = [], None, 0.
    events = output.with_name('navigation.jsonl').open('w', encoding='utf-8')
    for row in rows:
        t = float(row['time'])
        xy, forward = None, None
        if int(row['valid']):
            full += 1
            xy = basis @ (np.array([float(row['c'+a]) for a in 'xyz'])-origin)
            forward = basis @ [float(row['f'+a]) for a in 'xyz']
            horizontal_heading += np.linalg.norm(forward) >= np.sin(np.radians(10.))
            if gap_start is not None:
                gaps.append(dict(start_s=gap_start, end_s=t, duration_s=t-gap_start))
                gap_start = None
        else:
            if gap_start is None:
                gap_start = t
            if row.get('heading_only_fx'):
                heading += 1
                forward = basis @ [float(row['heading_only_f'+a]) for a in 'xyz']
            drops += row.get('status') == 'dropped'
        # The real server receives processed pose events, not synthetic events
        # for frames dropped by the latest-frame input queue.
        emitted = row.get('status') != 'dropped'
        cue = (guide.update(t, xy, forward, heading_only=xy is None and forward is not None)
               if emitted else dict(state='not_processed',instruction=None))
        states[cue['state']] += 1
        if cue['instruction']:
            instructions[cue['instruction']] += 1
        event = dict(time=t,frame=int(row['frame']),valid=int(row['valid']),xy=xy.tolist() if xy is not None else None,
                     forward_xy=forward.tolist() if forward is not None else None,guide=cue)
        if emitted and guide.changed_plan is not None:
            event['planned_route'] = guide.changed_plan
        events.write(json.dumps(event,ensure_ascii=False,separators=(',',':'))+'\n')
    events.close()
    if gap_start is not None:
        interval = float(np.median(np.diff([float(r['time']) for r in rows]))) if len(rows)>1 else 0.
        end = float(rows[-1]['time'])+interval
        gaps.append(dict(start_s=gap_start,end_s=end,duration_s=end-gap_start))
    nodes = [n for n in graph['nodes'] if n.get('sample_index') is not None]
    coverage = Counter(plan_route(graph,current_time_s=n['time_s'])['reason'] for n in nodes)
    original = json.loads(output.with_suffix('.json').read_bytes())
    frozen = json.loads((reference.directory/'frozen.json').read_bytes())
    sources = frozen.get('training_sources', [])
    with video.open('rb') as handle:
        digest = hashlib.file_digest(handle, 'sha256').hexdigest()
    hashes = [source.get('sha256') for source in sources]
    in_map = digest in hashes or digest == frozen.get('sha256')
    membership = ('in-map replay' if in_map else 'held-out video') if sources and all(hashes) else 'training membership unknown'
    report = dict(validation=membership+'; no independent pose ground truth',
                  input_video=video.name,input_sha256=digest,training_sources=[s['file'] for s in sources],
                  camera_calibration='Map intrinsics reused; test-video intrinsics not independently measured',
                  map_geometry_status=graph.get('geometry_status'),map_geometry_error=graph.get('geometry_error'),
                  input_frames=len(rows), valid_pose_frames=full,
                  valid_pose_percent=100*full/len(rows),
                  valid_position_and_horizontal_heading_frames=int(horizontal_heading),
                  valid_position_and_horizontal_heading_percent=100*int(horizontal_heading)/len(rows),
                  heading_only_frames=heading, navigation_enabled=graph.get('navigation_enabled',True),
                  dropped_frames=drops, longest_without_position_s=max((g['duration_s'] for g in gaps),default=0.),
                  processed_pose_percent=100*full/max(1,len(rows)-drops),
                  longest_gaps=sorted(gaps,key=lambda g:-g['duration_s'])[:10],
                  navigation_states=dict(states), instructions=dict(instructions),
                  recorded_node_route_results=dict(coverage), graph_components=graph['component_count'],
                  graph_nodes=len(graph['nodes']),graph_edges=len(graph['edges']),
                  accepted_junctions=sum(c['accepted'] for c in graph['junction_candidates']),
                  tracker=original)
    output.with_name('evaluation.json').write_text(json.dumps(report,ensure_ascii=False,indent=2),encoding='utf-8')
    print(json.dumps(report,ensure_ascii=False,indent=2),flush=True)
    return report


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('video',nargs='?',type=resolve_video)
    parser.add_argument('--map',type=Path,help='Default: map/current.json')
    parser.add_argument('--output',type=Path,default=ROOT/'.cache/route_sample1/replay/results.csv')
    parser.add_argument('--analyze-only',action='store_true')
    parser.add_argument('--limit',type=float,default=0.)
    args=parser.parse_args()
    args.video = args.video or resolve_video('route_sample1')
    reference=read_map(args.map)
    args.output.parent.mkdir(parents=True,exist_ok=True)
    if not args.analyze_only:
        command=[sys.executable,'-X','utf8','-u',str(ROOT/'app/tracker/online.py'),
                 '--video',str(args.video),'--map',str(reference.directory),
                 '--model',str(reference.model),'--bank',str(reference.bank),
                 '--mode',reference.mode,*reference.extra_args,'--out',str(args.output),
                 '--live-jsonl',str(args.output.with_name('poses.jsonl')),
                 '--limit',str(args.limit)]
        with args.output.with_name('tracker.log').open('w',encoding='utf-8') as log:
            subprocess.run(command,cwd=ROOT,stdout=log,stderr=subprocess.STDOUT,check=True)
    analyze(reference,args.output,args.video)


if __name__=='__main__':
    main()
