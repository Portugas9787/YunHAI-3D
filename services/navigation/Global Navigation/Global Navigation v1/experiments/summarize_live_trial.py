"""Summarize a measured live trial without inventing missing poses or accuracy."""
import argparse
import csv
import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont


def load(path):
    return json.loads(path.read_text(encoding='utf-8'))


def font(size, bold=False):
    return ImageFont.truetype('C:/Windows/Fonts/msyhbd.ttc' if bold else 'C:/Windows/Fonts/msyh.ttc', size)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('trial', type=Path)
    parser.add_argument('map', type=Path)
    parser.add_argument('--baseline', type=Path, required=True)
    args = parser.parse_args()
    probe = load(args.trial/'summary.json')
    stats = load(args.trial/'server_run/results.json')
    rows = list(csv.DictReader((args.trial/'server_run/results.csv').open(encoding='utf-8', newline='')))
    old = load(args.baseline)
    events = [json.loads(line) for line in (args.trial/'received_events.jsonl').read_text(encoding='utf-8').splitlines()]
    measured_delays = [e['probe_receipt']['source_delay_ms'] for e in events
                       if e.get('event') == 'pose' and e.get('valid') and
                       e.get('probe_receipt', {}).get('source_delay_ms') is not None]
    graph = load(args.map/'route_graph.json')
    plan = load(args.map/'initial_plan.json')
    coords = load(args.map/'coordinates.json')
    duration = float(probe['video_duration_s'])
    valid = [r['valid'] == '1' for r in rows]
    gaps, beginning = [], None
    for i, row in enumerate(rows):
        t = float(row['time'])
        if not valid[i] and beginning is None:
            beginning = t
        if valid[i] and beginning is not None:
            gaps.append(dict(start_s=beginning, end_s=t, duration_s=t-beginning))
            beginning = None
    if beginning is not None:
        gaps.append(dict(start_s=beginning, end_s=duration, duration_s=duration-beginning))
    blocks = []
    for a in range(0, int(duration)+1, 10):
        batch = [r for r in rows if a <= float(r['time']) < a+10]
        blocks.append(dict(start_s=a, valid_percent=100*sum(r['valid']=='1' for r in batch)/max(1,len(batch))))
    report = dict(source=stats['source'], frames=len(rows), valid=sum(valid),
                  valid_percent=100*sum(valid)/len(rows), heading_only=stats['heading_only_frames'],
                  dropped=stats['dropped'], longest_no_position=max(gaps,key=lambda x:x['duration_s']),
                  no_position_intervals=sorted(gaps,key=lambda x:-x['duration_s']), blocks=blocks,
                  baseline_valid_percent=old['valid_pose_percent'],
                  tracker_wall_s=stats['stream_wall_s'], source_duration_s=duration,
                  http_delay_ms=probe['delay_ms'], guide_event_counts=probe['guide_states'],
                  valid_pose_http_delay_ms_p50_p95_max=np.percentile(measured_delays,[50,95,100]).tolist() if measured_delays else None,
                  emitted_pose_events=probe['event_counts']['pose'],
                  interpretation='Output availability, not measured pose or navigation accuracy; no ground truth.')
    (args.trial/'analysis.json').write_text(json.dumps(report,ensure_ascii=False,indent=2),encoding='utf-8')
    image = Image.new('RGB',(1450,1050),'#f6f8f4')
    draw = ImageDraw.Draw(image)
    draw.text((35,25),'旧地图复用：route_sample2 原速输入测试',font=font(31,True),fill='#173f45')
    draw.text((35,77),'橙色：A* 候选路线   青色：实际返回的位置片段   灰色：已记录路网',font=font(21),fill='#516a70')
    points=np.asarray([n['xy'] for n in graph['nodes']]); lo,hi=points.min(0),points.max(0)
    scale=640/max(np.ptp(points,axis=0)); center=(lo+hi)/2
    def px(p): return tuple((np.asarray(p)-center)*[scale,-scale]+[420,500])
    for edge in graph['edges']:
        path=edge['path_relative_xy']
        if len(path)>1: draw.line([px(p) for p in path],fill='#bbc9c2',width=3)
    if plan['reachable']: draw.line([px(p) for p in plan['path_relative_xy']],fill='#c77b2e',width=5)
    basis,origin=np.asarray(coords['basis']),np.asarray(coords['origin'])
    previous=None
    for row,ok in zip(rows,valid):
        if not ok:
            previous=None
            continue
        pos=basis@(np.asarray([float(row[k]) for k in ('cx','cy','cz')])-origin)
        t=float(row['time'])
        if previous is not None and t-previous[0]<=.2:
            draw.line([px(previous[1]),px(pos)],fill='#087c82',width=3)
        previous=t,pos
    nodes={n['id']:n for n in graph['nodes']}
    for key,label in [('start_node_id','A'),('default_goal_node_id','B')]:
        x,y=px(nodes[graph[key]]['xy']); draw.ellipse((x-13,y-13,x+13,y+13),fill='#173f45')
        draw.text((x,y),label,font=font(17,True),anchor='mm',fill='white')
    draw.text((850,145),'位置与朝向输出比例',font=font(25,True),fill='#173f45')
    for y,label,value,color in [(205,'旧地图',old['valid_pose_percent'],'#9cacaa'),(285,'新部分地图',report['valid_percent'],'#087c82')]:
        draw.text((850,y),f'{label}  {value:.1f}%',font=font(22),fill='#173f45')
        draw.rectangle((850,y+36,1360,y+54),fill='#e1e7e1')
        draw.rectangle((850,y+36,850+510*value/100,y+54),fill=color)
    facts=[f"输入 {len(rows):,} 帧 · 返回位置 {sum(valid):,} 帧",
           f"仅朝向 {stats['heading_only_frames']:,} 帧 · 丢帧 {stats['dropped']}",
           f"最长无位置 {report['longest_no_position']['duration_s']:.2f} 秒",
           f"输入时长 {duration:.2f} 秒",
           f"定位处理 {stats['stream_wall_s']:.2f} 秒",
           f"HTTP 位姿延迟 P95 {probe['delay_ms']['p95']:.0f} ms",
           '可找到 A → B；仍有断开的支路。',
           '不在路网上或位置不明时暂停箭头。',
           '局部位姿仍有跳动，尚未通过验收。']
    for i,line in enumerate(facts): draw.text((850,390+i*45),line,font=font(21),fill='#435e64')
    draw.text((35,865),'每 10 秒的位置输出比例：浅灰为旧地图，青色为新部分地图',font=font(20),fill='#173f45')
    for i,block in enumerate(blocks):
        x=45+i*137; y=993
        old_value=old['blocks'][i]['valid_percent']
        draw.rectangle((x,y-old_value*.7,x+34,y),fill='#b8c5bd')
        draw.rectangle((x+39,y-block['valid_percent']*.7,x+73,y),fill='#087c82')
        draw.text((x,y+6),f"{block['start_s']}s",font=font(16),fill='#435e64')
    draw.text((35,820),'空白与断线不推断可走；比例不是位置准确率。没有米制标定与实测真值。',font=font(20),fill='#935f35')
    image.save(args.trial/'comparison.png')
    print(json.dumps(report,ensure_ascii=False,indent=2))


if __name__=='__main__': main()
