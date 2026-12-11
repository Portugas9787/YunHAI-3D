"""Plot an already completed, bound holdout replay; never starts inference.

Only CSV/JSON/JSONL are read. Runtime coordinates project actual query output.
No model, training camera trajectory, interpolation, or road snapping is used.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import os
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))
import evaluate_holdout_replay_20261204 as evaluator

KINDS = evaluator.KINDS
COLORS = {'position_and_heading': '#167D8D', 'heading_only': '#D99929', 'unknown': '#8995A5'}
LABELS = {'position_and_heading': 'Position + heading', 'heading_only': 'Heading only', 'unknown': 'Unknown'}
INK = '#203443'
BG = '#FAFCFD'


def compare_values(actual, expected, label):
    if isinstance(expected, dict):
        if not isinstance(actual, dict) or set(actual) != set(expected):
            raise ValueError(f'{label}: keys differ')
        for k in expected:
            compare_values(actual[k], expected[k], label+'.'+k)
    elif isinstance(expected, list):
        if not isinstance(actual, list) or len(actual) != len(expected):
            raise ValueError(f'{label}: list length differs')
        for a, b in zip(actual, expected):
            compare_values(a, b, label)
    elif isinstance(expected, (float, int)) and not isinstance(expected, bool):
        if not isinstance(actual, (float, int)) or not math.isclose(actual, expected, abs_tol=1e-8, rel_tol=1e-9):
            raise ValueError(f'{label}: numeric value differs')
    elif actual != expected:
        raise ValueError(f'{label}: value differs')


def derive_plot_data(report, rows, events, coordinates, graph):
    metadata = report['video_metadata']
    recomputed = evaluator.summarize_rows(rows, duration_s=metadata['duration_s'], input_frames=metadata['frames'],
        events=events, nominal_fps=metadata['nominal_average_fps'])
    for key in ('duration_s', 'frame_counts', 'coverage_seconds', 'coverage_percent', 'blocks_10s',
                'sampling', 'longest_no_position', 'no_position_intervals', 'http_receipt'):
        compare_values(report[key], recomputed[key], key)
    for event in events:
        if event.get('event') != 'pose':
            continue
        row = rows[int(event['frame'])]
        kind = evaluator.classify(row)
        prefixes = ('c', 'f') if kind == KINDS[0] else ('heading_only_f',) if kind == KINDS[1] else ()
        for prefix in prefixes:
            compare_values(evaluator.vector(event, prefix), evaluator.vector(row, prefix), 'SSE pose/'+prefix)
    basis, origin = coordinates['basis'], coordinates['origin']
    if len(basis) != 2 or any(len(v) != 3 for v in basis) or len(origin) != 3:
        raise ValueError('Expected a 2x3 runtime projection basis and 3D origin')
    if not all(math.isfinite(float(x)) for v in [*basis, origin] for x in v):
        raise ValueError('Nonfinite runtime projection')
    def project(vector, point=False):
        delta = [float(x)-float(o) if point else float(x) for x,o in zip(vector, origin)]
        return [sum(float(a)*b for a,b in zip(axis, delta)) for axis in basis]
    duration, cap = report['duration_s'], report['sampling']['support_cap_s']
    intervals, positions, segments = [], [], []
    times = [float(r['time']) for r in rows]
    if times[0] > 0:
        intervals.append((0., times[0], 'unknown'))
    for i, row in enumerate(rows):
        t, kind = times[i], evaluator.classify(row)
        end = times[i+1] if i+1 < len(rows) else duration
        measured_end = t if row.get('status') == 'dropped' else min(end, t+cap)
        if measured_end > t:
            intervals.append((t, measured_end, kind))
        if measured_end < end:
            intervals.append((measured_end, end, 'unknown'))
        if kind != KINDS[0]:
            continue
        item = dict(frame=i, time_s=t, xy=project(evaluator.vector(row, 'c'), True),
                    forward_xy=project(evaluator.vector(row, 'f')))
        if positions and positions[-1]['frame'] == i-1 and t-positions[-1]['time_s'] <= cap+1e-9:
            segments.append([len(positions)-1, len(positions)])
        positions.append(item)
    node_xy = {n['id']: n['xy'] for n in graph['nodes']}
    paths = []
    for edge in graph['edges']:
        path = edge.get('path_relative_xy') or [node_xy[edge['source']], node_xy[edge['target']]]
        if any(len(p) != 2 or not all(math.isfinite(float(x)) for x in p) for p in path):
            raise ValueError('Nonfinite route graph coordinates')
        paths.append(path)
    if not paths and not positions:
        raise ValueError('Neither runtime road graph nor measured query position is available')
    return dict(report=report, intervals=intervals, positions=positions, position_segments=segments,
                graph_paths=paths, source=report['http_receipt']['source'],
                route_graph_navigation_enabled=graph.get('navigation_enabled'),
                projection_method='runtime basis @ (CSV center - runtime origin)',
                query_trajectory_interpolated=False, unknown_frames_connected=False,
                training_trajectory_used_as_query=False, road_snapping_applied=False)


def load_bound_inputs(evaluation, csv_path, events_path, map_dir):
    report = evaluator.load(evaluation)
    expected = [(csv_path, report['artifacts']['csv']['sha256']),
                (events_path, report['artifacts']['events']['sha256']),
                (map_dir/'frozen.json', report['provenance']['runtime_frozen']['sha256']),
                (map_dir/'query_camera.json', report['provenance']['query_camera']['sha256']),
                (map_dir/'coordinates.json', report['provenance']['runtime_coordinates']['sha256']),
                (map_dir/'route_graph.json', report['provenance']['runtime_route_graph']['sha256']),
                (Path(evaluator.__file__), report['artifacts']['evaluator']['sha256'])]
    for path, digest in expected:
        if evaluator.digest(path) != digest:
            raise ValueError(f'Evaluation artifact hash mismatch: {path}')
    if not report['provenance'].get('server_session', {}).get('verified'):
        raise ValueError('Evaluation must include a verified running-server /session binding')
    coords_path, graph_path = map_dir/'coordinates.json', map_dir/'route_graph.json'
    coords, graph = evaluator.load(coords_path), evaluator.load(graph_path)
    for key, path in [('map_coordinates_sha256', coords_path), ('map_frozen_sha256', map_dir/'frozen.json')]:
        if graph.get(key) != evaluator.digest(path):
            raise ValueError(f'Route graph runtime binding mismatch: {key}')
    with Path(csv_path).open(encoding='utf-8-sig', newline='') as f:
        rows = list(csv.DictReader(f))
    events = [json.loads(line) for line in Path(events_path).read_text(encoding='utf-8-sig').splitlines() if line.strip()]
    data = derive_plot_data(report, rows, events, coords, graph)
    paths = [evaluation, csv_path, events_path, map_dir/'frozen.json', map_dir/'query_camera.json', coords_path, graph_path]
    data['artifacts'] = {str(Path(p).resolve()): evaluator.artifact(p) for p in paths}
    return data


def font(size, bold=False):
    from PIL import ImageFont
    root = Path(os.environ.get('WINDIR', 'C:/Windows'))/'Fonts'
    for name in (('segoeuib.ttf', 'msyhbd.ttc') if bold else ('segoeui.ttf', 'msyh.ttc')):
        if (root/name).is_file():
            return ImageFont.truetype(str(root/name), size)
    return ImageFont.load_default(size=size)


def text(draw, xy, value, size=20, fill=INK, bold=False, anchor=None):
    draw.text(xy, str(value), font=font(size, bold), fill=fill, anchor=anchor)


def time_color(t, duration):
    start, end = (17, 112, 132), (218, 112, 44)
    ratio = min(1., max(0., t/duration))
    return tuple(round(a+(b-a)*ratio) for a,b in zip(start,end))


def new_canvas(size, title, caption):
    from PIL import Image, ImageDraw
    image = Image.new('RGB', size, BG)
    draw = ImageDraw.Draw(image)
    text(draw, (38, 24), title, 30, bold=True)
    text(draw, (40, 67), caption, 16)
    return image, draw


def draw_overlay(data, caption):
    report, points = data['report'], data['positions']
    image, draw = new_canvas((1240, 1080), 'Held-out query output over the runtime road graph', caption)
    coords = [p for path in data['graph_paths'] for p in path] + [p['xy'] for p in points]
    lo = [min(p[i] for p in coords) for i in (0,1)]
    hi = [max(p[i] for p in coords) for i in (0,1)]
    span = max(hi[0]-lo[0], hi[1]-lo[1], .001)
    scale = 790/(span*1.10)
    mid = [(a+b)/2 for a,b in zip(lo,hi)]
    def px(p):
        return (620+(p[0]-mid[0])*scale, 532-(p[1]-mid[1])*scale)
    for path in data['graph_paths']:
        if len(path)>1:
            draw.line([px(p) for p in path], fill='#D0D7DE', width=2)
    for a,b in data['position_segments']:
        draw.line([px(points[a]['xy']), px(points[b]['xy'])], fill=time_color(points[b]['time_s'], report['duration_s']), width=2)
    for p in points:
        x,y = px(p['xy'])
        draw.ellipse((x-2,y-2,x+2,y+2), fill=time_color(p['time_s'],report['duration_s']))
    last_arrow = -math.inf
    for p in points:
        if p['time_s']-last_arrow < 1.:
            continue
        f = p['forward_xy']; norm = math.hypot(*f)
        if norm <= 1e-8:
            continue
        x,y = px(p['xy']); dx,dy = f[0]/norm*13, -f[1]/norm*13
        draw.line([(x,y),(x+dx,y+dy)], fill='#263E4D', width=1)
        draw.polygon([(x+dx,y+dy),(x+.55*dx-.2*dy,y+.55*dy+.2*dx),(x+.55*dx+.2*dy,y+.55*dy-.2*dx)], fill='#263E4D')
        last_arrow = p['time_s']
    for p,label in ((points[0], 'first valid'), (points[-1], 'last valid')) if points else ():
        x,y=px(p['xy']); draw.ellipse((x-6,y-6,x+6,y+6), outline=INK, width=2)
        text(draw,(x+9,y-20),f'{label} {p["time_s"]:.2f}s',16)
    # Include all measured positions in the bounds, even an isolated correction.
    for i in range(5):
        value=lo[0]+(hi[0]-lo[0])*i/4
        x,_=px([value,mid[1]])
        text(draw,(x,953),f'{value:.3f}',15,anchor='mt')
    text(draw,(620,980),'Map X / Y: arbitrary monocular units; equal axis scale; no metric ground truth',17,anchor='mt')
    text(draw,(42,100),'Gray: runtime recorded roads   Color: actual query output   Arrows: measured heading',17)
    text(draw,(42,1020),'Unknown / heading-only frames have no position and break the query line. No interpolation or road snapping.',16)
    text(draw,(42,1046),f'Query time color: start teal → end orange. {len(points)} position outputs; {report["http_receipt"]["position_updates"]} delivered via SSE.',16)
    return image


def draw_timeline(data, caption):
    from PIL import ImageColor
    report = data['report']; duration = report['duration_s']
    image,draw = new_canvas((1400,460),'Full input-time output availability',caption)
    left,width,top = 220,1120,125
    weights = {kind:[0.]*width for kind in KINDS}
    for a,b,kind in data['intervals']:
        for x in range(max(0,int(a/duration*width)), min(width,math.ceil(b/duration*width))):
            overlap=max(0.,min(b,(x+1)*duration/width)-max(a,x*duration/width))
            weights[kind][x] += overlap/(duration/width)
    for j,kind in enumerate(KINDS):
        y=top+j*65
        text(draw,(38,y+8),LABELS[kind],20)
        color=ImageColor.getrgb(COLORS[kind])
        for x,w in enumerate(weights[kind]):
            alpha=min(1.,max(0.,w))
            rgb=tuple(round(255+(c-255)*alpha) for c in color)
            draw.line([(left+x,y),(left+x,y+36)],fill=rgb)
        draw.rectangle((left,y,left+width,y+36),outline='#CDD5DC')
        text(draw,(left+width,y+41),f'{report["coverage_seconds"][kind]:.3f}s  /  {report["coverage_percent"][kind]:.2f}%',14,anchor='rt')
    for t in [*range(0,math.ceil(duration),10),duration]:
        x=left+t/duration*width
        text(draw,(x,333),f'{t:g}s' if isinstance(t,int) else f'{t:.2f}s',15,anchor='mt')
    gap=report.get('longest_no_position')
    gap_text='none' if gap is None else f'{gap["start_s"]:.3f}–{gap["end_s"]:.3f}s ({gap["duration_s"]:.3f}s)'
    text(draw,(38,375),f'Longest no-position interval (heading-only + unknown): {gap_text}',20)
    text(draw,(38,409),'Input PTS coverage, including dropped frames. Pixel shading is time occupancy; percentages use exact durations.',16)
    text(draw,(38,433),f'Measured support cap {report["sampling"]["support_cap_s"]*1000:.1f} ms; uncovered PTS gaps remain unknown. These are availability metrics, not accuracy.',16)
    return image


def draw_blocks(data, caption):
    report=data['report']; blocks=report['blocks_10s']
    image,draw=new_canvas((1200,680),'Availability by input-time block (time weighted)',caption)
    left,right,top,bottom=100,1150,160,535
    for value in range(0,101,25):
        y=bottom-(bottom-top)*value/100
        draw.line([(left,y),(right,y)],fill='#DFE5EA')
        text(draw,(left-15,y),f'{value}%',17,anchor='rm')
    slot=(right-left)/max(1,len(blocks))
    for i,block in enumerate(blocks):
        x=left+slot*(i+.15); width=slot*.7; y=bottom
        for kind in KINDS:
            pct=block['coverage_percent'][kind]; new_y=y-(bottom-top)*pct/100
            draw.rectangle((x,new_y,x+width,y),fill=COLORS[kind])
            if pct >= 10:
                text(draw,(x+width/2,(new_y+y)/2),f'{pct:.1f}%',17,fill='white',anchor='mm')
            y=new_y
        text(draw,(x+width/2,bottom+12),f'{block["start_s"]:g}–{block["end_s"]:.2f}s',16,anchor='mt')
    for i,kind in enumerate(KINDS):
        x=70+i*360; draw.rectangle((x,111,x+19,130),fill=COLORS[kind]);text(draw,(x+29,107),LABELS[kind],20)
    text(draw,(42,600),'Denominator: actual duration of each block, including the shorter final block and all dropped frames.',17)
    text(draw,(42,628),'This measures emitted output availability. Neither registration counts nor reprojection residuals are pose accuracy.',17)
    return image


def render_plots(data, output_dir, caption):
    output_dir=Path(output_dir); output_dir.mkdir(parents=True,exist_ok=True)
    names=[('trajectory_overlay.png',draw_overlay),('availability_timeline.png',draw_timeline),('availability_10s.png',draw_blocks)]
    if any((output_dir/name).exists() for name,_ in names):
        raise ValueError('Choose a fresh output directory; existing figures are preserved')
    paths=[]
    for name,draw in names:
        path=output_dir/name;draw(data,caption).save(path);paths.append(path)
    return paths


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    for name in ('evaluation','csv','events','map','output-dir'):
        parser.add_argument('--'+name,type=Path,required=True)
    args=parser.parse_args()
    if (args.output_dir/'visualization.json').exists():
        parser.error('Choose a new output directory to preserve prior figures')
    data=load_bound_inputs(args.evaluation,args.csv,args.events,args.map)
    report=data['report']; provenance=report['provenance']
    caption=f'{data["source"]} | query SHA {provenance["query_video"]["sha256"][:12]} | map SHA {provenance["runtime_frozen"]["sha256"][:12]} | held-out output, not ground truth'
    paths=render_plots(data,args.output_dir,caption)
    index={k:v for k,v in data.items() if k not in ('report','graph_paths')}
    index.update(schema='holdout_replay_visualization_v1',figures=[evaluator.artifact(p) for p in paths],
        script=evaluator.artifact(Path(__file__)),metric_accuracy_measured=False,
        runtime_or_model_modified=False,training_positions_plotted_as_query=False,
        source_roles='16 sources train the map; video7 is the query; historical development is not a never-seen blind test',
        no_position_heading_placement='Heading-only frames appear in availability charts; no location is invented for their direction.')
    (args.output_dir/'visualization.json').write_text(json.dumps(index,ensure_ascii=False,indent=2,allow_nan=False)+'\n',encoding='utf-8')
    print(json.dumps({'output_dir':str(args.output_dir.resolve()),'figures':[p.name for p in paths],'actual_position_outputs':len(data['positions'])},ensure_ascii=False))


if __name__=='__main__':
    main()
