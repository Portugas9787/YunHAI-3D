"""Render logged measured poses and exact production UI cues, without inference/browser."""
import argparse
from bisect import bisect_right
from collections import Counter, deque
from fractions import Fraction
from functools import lru_cache
import json
import math
from pathlib import Path

import av
import numpy as np
from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parents[1]
parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument('run', type=Path, help='Completed live probe with ui_trace.jsonl')
parser.add_argument('--source', type=Path, required=True)
parser.add_argument('--output', type=Path, required=True)
parser.add_argument('--background', type=Path)
parser.add_argument('--fps', type=int, default=30)
args = parser.parse_args()
if not 1 <= args.fps <= 60:parser.error('--fps must be 1..60')
RUN, SOURCE, TARGET = args.run.resolve(), args.source.resolve(), args.output.resolve()
HERE = TARGET.parent
HERE.mkdir(parents=True, exist_ok=True)
W, H = 1536, 864
INK, MUTED = '#173c38', '#647b76'
TEAL, ORANGE, PURPLE = '#087f79', '#d8832f', '#8063b4'
PAPER, MAP = '#f0f4ef', '#edf2eb'
MODE_LABELS = {'confirmed':'新确认导航', 'continued':'沿旧路线短时计算', 'held':'保留旧指令', 'unavailable':'暂无导航提示'}
MODE_COLORS = {'confirmed':'#137c69', 'continued':'#a77014', 'held':'#8866a8', 'unavailable':'#788680'}


@lru_cache(None)
def font(size, bold=False):
    return ImageFont.truetype('C:/Windows/Fonts/msyhbd.ttc' if bold else 'C:/Windows/Fonts/msyh.ttc', size)


def text(draw, xy, s, size=22, color=INK, bold=False, anchor=None):
    draw.text(xy, str(s), font=font(size, bold), fill=color, anchor=anchor)


def fit_text(draw, xy, s, width, size=26, color=INK, bold=False, anchor=None):
    while draw.textlength(s, font=font(size,bold)) > width and size > 15:
        size -= 1
    text(draw,xy,s,size,color,bold,anchor)


def pointer(draw, p, f=(0,-1), length=27, color=TEAL):
    a=np.asarray(f,dtype=float); n=np.linalg.norm(a)
    if n < 1e-10:return
    a=a/n; side=np.array([-a[1],a[0]]); p=np.asarray(p)
    tip=p+a*length; left=tip-a*12+side*6; right=tip-a*12-side*6
    draw.line([tuple(p),tuple(tip-a*5)],fill='white',width=8)
    draw.line([tuple(p),tuple(tip-a*5)],fill=color,width=4)
    draw.polygon([tuple(tip),tuple(left),tuple(right)],fill=color)
    x,y=p; draw.ellipse((x-6,y-6,x+6,y+6),fill=color,outline='white',width=2)


ARROWS={
 'direction':[(50,4),(79,39),(60,39),(60,93),(40,93),(40,39),(21,39)],
 'bend':[(8,92),(8,55),(10,44),(16,34),(25,27),(37,24),(58,24),(58,6),(96,33),(58,60),(58,42),(38,42),(32,44),(28,48),(26,55),(26,92)],
 'uturn':[(9,94),(9,40),(12,27),(20,16),(31,10),(44,8),(57,11),(67,18),(73,28),(76,40),(76,54),(92,54),(67,88),(42,54),(58,54),(58,41),(56,34),(51,28),(44,26),(36,27),(30,32),(27,41),(27,94)]}


def arrow(symbol, angle, size=88):
    kind='bend' if str(symbol).startswith('bend-') else 'uturn' if str(symbol).startswith('uturn') else 'direction'
    im=Image.new('RGBA',(300,300)); d=ImageDraw.Draw(im)
    pts=ARROWS[kind]
    if str(symbol).endswith('left'):pts=[(100-x,y) for x,y in pts]
    d.polygon([(x*2+50,y*2+50) for x,y in pts],fill=PURPLE)
    if kind=='direction':im=im.rotate(-float(angle),resample=Image.Resampling.BICUBIC)
    return im.resize((size,size),Image.Resampling.LANCZOS)


def read_jsonl(path):
    return [json.loads(s) for s in path.read_text(encoding='utf-8-sig').splitlines() if s.strip()]


def main():
    meta=json.loads((RUN/'map.json').read_bytes())
    events=[e for e in read_jsonl(RUN/'received_events.jsonl') if e['event']=='pose']
    traces=read_jsonl(RUN/'ui_trace.jsonl')
    assert len(events)==len(traces) and all(e['frame']==t['frame'] for e,t in zip(events,traces))
    times=[float(e['time']) for e in events]
    assert all(a<b for a,b in zip(times,times[1:]))
    basis=np.asarray(meta['basis']); origin=np.asarray(meta['origin']); px0=np.asarray(meta['px0']); scale=meta['scale']; size=meta['size']; hires=2
    def pixel(xy):return px0+np.asarray(xy)*[scale,-scale]
    def project(e,prefix,point=False):
        v=np.array([e[prefix+a] for a in 'xyz']); return (basis@(v-origin if point else v))*[scale,-scale]+(px0 if point else 0)
    bg=Image.new('RGB',(size*hires,size*hires),MAP)
    if args.background:
        with Image.open(args.background) as cloud:
            assert cloud.size==(size,size), 'Background and map projection sizes differ'
            bg=cloud.convert('RGB').resize(bg.size,Image.Resampling.LANCZOS)
    bd=ImageDraw.Draw(bg)
    nodes={n['id']:n['xy'] for n in meta['route_graph']['nodes']}
    raw=meta['route_graph']['edges']; covered=set(); edge_ids={e['id'] for e in raw}
    display=meta['route_graph'].get('display_geometry',{})
    roads=[]; hidden={}
    if display.get('coordinate_frame')=='map_relative_xy':
        hidden=display.get('hidden_edge_representatives',{})
        for channel in display.get('channels',[]):
            if (len(channel.get('path_relative_xy',[]))>=2 and channel.get('edge_ids')
                    and all(eid in edge_ids for eid in channel['edge_ids'])):
                roads.append(channel['path_relative_xy']);covered.update(channel.get('edge_ids',[]))
    for edge in raw:
        if edge.get('id') not in covered and hidden.get(edge['id']) not in covered:
            roads.append(edge.get('path_relative_xy') or [nodes[edge['source']],nodes[edge['target']]])
    for path in roads:
        if len(path)>1:
            points=[tuple(pixel(p)*hires) for p in path]
            bd.line(points,fill='#b6c2b6',width=12,joint='curve')
            bd.line(points,fill='#d6dfd2',width=8,joint='curve')
    trail=Image.new('RGBA',bg.size); td=ImageDraw.Draw(trail)
    base=Image.new('RGB',(W,H),PAPER); d=ImageDraw.Draw(base)
    text(d,(24,23),'全局导航 · '+SOURCE.stem,31,bold=True)
    text(d,(1512,32),'测试结果回放',21,MUTED,anchor='ra')
    text(d,(26,74),'2026-12-08 实测记录  ·  原视频时间同步  ·  已记录的定位与导航显示',18,MUTED)
    for x,title,sub in [(24,'实时视频','原始 RGB 画面'),(528,'导航路线','全局已走路网'),(1032,'导航方向','镜头朝上 · 局部路线')]:
        d.rounded_rectangle((x,113,x+480,775),radius=18,fill='white',outline='#d8e2d9',width=1)
        text(d,(x+16,130),title,24,bold=True);text(d,(x+464,138),sub,16,MUTED,anchor='ra')
    text(d,(26,800),'灰：已走路网    橙：当前显示路线    青：有效定位轨迹与朝向',18,MUTED)
    text(d,(26,829),'未知位置时隐藏当前位置；失位处轨迹断开。沿用提示单独标记。',17,MUTED)
    text(d,(1512,829),'地图仅覆盖已走区域',17,MUTED,anchor='ra')
    previous=None; latest=None; latest_trace=None; display_route=meta['initial_plan']; route_cache_key=None; route_bg=bg
    recent=deque(); eidx=0; count=0; stamps=[]; pose_counts=Counter(); sample_meta=[]
    sample_frames={0,52,164,311,900,1599,meta['video_frames']-1}
    next_output=0.
    for mode in MODE_LABELS:
        t=next((x for x in traces if x['display_mode']==mode),None)
        if t:sample_frames.add(t['frame'])
    with av.open(str(SOURCE)) as src,av.open(str(TARGET),'w',options={'movflags':'+faststart'}) as dst:
        st=src.streams.video[0];st.codec_context.thread_count=2
        enc=dst.add_stream('libx264',rate=args.fps);enc.width=W;enc.height=H;enc.pix_fmt='yuv420p'
        enc.time_base=enc.codec_context.time_base=st.time_base
        enc.options={'crf':'21','preset':'veryfast','threads':'4','bf':'0'}
        for index,frame in enumerate(src.decode(st)):
            if index==0:epoch=frame.pts
            clk=float((frame.pts-epoch)*st.time_base)
            while eidx<len(events) and times[eidx] <= clk+1e-6:
                e=events[eidx]; ui=traces[eidx];eidx+=1
                if 'display_route' in e:display_route=e['display_route']
                good=bool(e['valid']) and bool(ui['pose_present'])
                p=project(e,'c',True) if good else None
                linked=good and previous is not None and int(e['frame'])==previous['frame']+1 and 0<float(e['time'])-previous['t']<=.24
                if linked:td.line([tuple(previous['p']*hires),tuple(p*hires)],fill=TEAL,width=5)
                if good:
                    previous={'frame':int(e['frame']),'t':float(e['time']),'p':p}
                    recent.append({'p':p,'t':float(e['time']),'link':linked})
                else:previous=None
                latest,latest_trace=e,ui
            while recent and recent[0]['t']<clk-5:recent.popleft()
            if clk+1e-6 < next_output:continue
            next_output=(math.floor(clk*args.fps+1e-6)+1)/args.fps
            stamps.append(clk)
            ui=latest_trace or {'display_mode':'unavailable','text':'等待首次定位','arrow_visible':False,'route_visible':False,'route_status':'等待首次定位','pose_present':False,'angle_text':'—'}
            mode=ui['display_mode']; mode_color=MODE_COLORS[mode]
            good=latest is not None and bool(latest['valid']) and ui['pose_present'] and clk-float(latest['time'])<=.24
            p=project(latest,'c',True) if good else None
            f=project(latest,'f') if good else None
            key=(display_route.get('revision'),bool(ui['route_visible']))
            if key!=route_cache_key:
                route_bg=bg.copy();rd=ImageDraw.Draw(route_bg)
                path=display_route.get('display_path_relative_xy') or display_route.get('path_relative_xy') or []
                if ui['route_visible'] and len(path)>1:
                    points=[tuple(pixel(q)*hires) for q in path]
                    rd.line(points,fill=ORANGE,width=17,joint='curve');rd.line(points,fill='#fff1d7',width=10,joint='curve')
                    for xy,label in [(points[0],'S'),(points[-1],'E')]:
                        x,y=xy;rd.ellipse((x-8,y-8,x+8,y+8),fill=ORANGE,outline='white',width=2)
                        text(rd,(x+10,y-13),label,22,ORANGE,True)
                route_cache_key=key
            canvas=base.copy();d=ImageDraw.Draw(canvas)
            # Source camera, preserving orientation and aspect ratio.
            photo=frame.to_image();turn=int(round(frame.rotation/90))%4
            if turn:photo=photo.transpose([None,Image.Transpose.ROTATE_90,Image.Transpose.ROTATE_180,Image.Transpose.ROTATE_270][turn])
            photo.thumbnail((448,252),Image.Resampling.BILINEAR)
            d.rectangle((40,178,488,430),fill='#142622');canvas.paste(photo,(40+(448-photo.width)//2,178+(252-photo.height)//2))
            d.rounded_rectangle((40,447,488,513),radius=10,fill='#f3f0f8')
            if ui['arrow_visible']:
                ar=arrow(ui['symbol'],ui['angle'],48);canvas.paste(ar,(48,455),ar)
                fit_text(d,(107,467),ui['text'],365,22,PURPLE,True)
            else:fit_text(d,(57,466),ui['text'],415,23,MUTED,True)
            text(d,(40,554),f'{clk:05.2f}',44,bold=True);text(d,(184,578),f'/ {meta["video_duration_s"]:.2f} 秒',19,MUTED)
            status='位置＋朝向有效' if good else '仅有朝向 · 无当前位置' if latest and 'heading_only_fx' in latest else '位置未知'
            pose_counts[status]+=1
            text(d,(40,630),status,21,TEAL if good else '#a46b21',True)
            text(d,(40,669),f'视频帧 {index} / {meta["video_frames"]-1}',17,MUTED)
            text(d,(40,700),f'定位记录帧 {latest["frame"] if latest else "—"}',17,MUTED)
            d.rounded_rectangle((40,744,488,750),radius=3,fill='#e3e9e2')
            d.rounded_rectangle((40,744,40+448*min(1,clk/meta['video_duration_s']),750),radius=3,fill=TEAL)
            world=Image.alpha_composite(route_bg.convert('RGBA'),trail).convert('RGB').resize((448,448),Image.Resampling.LANCZOS)
            if good:pointer(ImageDraw.Draw(world),p*448/size,f)
            canvas.paste(world,(544,178))
            fit_text(d,(544,647),ui['route_status'],448,22,mode_color,True)
            text(d,(544,687),ui.get('plan_legend','当前规划路线'),18,MUTED)
            text(d,(544,722),'失位期间不补点、不连接轨迹',17,MUTED)
            local=Image.new('RGB',(448,292),MAP)
            if good and np.linalg.norm(f)>1e-8:
                local_source=route_bg.copy();ld=ImageDraw.Draw(local_source);last=None
                for r in recent:
                    if r['link'] and last is not None:ld.line([tuple(last*hires),tuple(r['p']*hires)],fill=TEAL,width=6)
                    last=r['p']
                yaw=math.atan2(f[0],-f[1]);co,si=math.cos(yaw),math.sin(yaw);zoom=448/(size*.22);cx,cy=224,292*.51
                a=hires*co/zoom;b=-hires*si/zoom;dd=hires*si/zoom;ee=hires*co/zoom
                coeff=(a,b,p[0]*hires-a*cx-b*cy,dd,ee,p[1]*hires-dd*cx-ee*cy)
                local=local_source.transform((448,292),Image.Transform.AFFINE,coeff,resample=Image.Resampling.BILINEAR,fillcolor=MAP)
                pointer(ImageDraw.Draw(local),(cx,cy),length=42)
            else:
                ld=ImageDraw.Draw(local);text(ld,(224,123),'等待有效位置',24,MUTED,True,anchor='mm')
                text(ld,(224,164),'当前位置未显示',17,MUTED,anchor='mm')
            canvas.paste(local,(1048,178))
            d.rounded_rectangle((1048,488,1496,528),radius=9,fill=mode_color)
            text(d,(1272,507),MODE_LABELS[mode],20,'white',True,anchor='mm')
            if ui['arrow_visible']:
                ar=arrow(ui['symbol'],ui['angle'],96);canvas.paste(ar,(1224,548),ar)
            else:text(d,(1272,592),'—',45,MUTED,anchor='mm')
            fit_text(d,(1272,663),ui['text'],438,28,PURPLE if ui['arrow_visible'] else MUTED,True,'mm')
            text(d,(1272,706),ui['angle_text'],20,MUTED,anchor='mm')
            age=ui.get('display_age_s')
            if mode in ('held','continued') and age is not None:text(d,(1272,744),f'距上次确认 {float(age):.2f} 秒',16,mode_color,anchor='mm')
            if index in sample_frames:
                sample=HERE/f'{TARGET.stem}_{index:04d}.png';canvas.save(sample)
                sample_meta.append({'frame':index,'source_time_s':clk,'pose_frame':latest['frame'] if latest else None,'text':ui['text'],'symbol':ui.get('symbol'),'angle':ui.get('angle'),'display_mode':mode,'current_position_shown':bool(good),'png':sample.name})
            out=av.VideoFrame.from_image(canvas);out.pts=frame.pts-epoch;out.time_base=st.time_base
            for pkt in enc.encode(out):dst.mux(pkt)
            count+=1
            if index%300==0:print(f'render {index}/{meta["video_frames"]}',flush=True)
        for pkt in enc.encode():dst.mux(pkt)
    assert index+1==meta['video_frames'] and eidx==len(events)
    decoded=[]
    with av.open(str(TARGET)) as check:
        codec=check.streams.video[0].codec_context.name
        assert codec=='h264'
        duration=float(check.duration/av.time_base)
        for f in check.decode(video=0):decoded.append(float(f.time))
    assert len(decoded)==count and np.allclose(decoded,stamps,atol=.0001,rtol=0)
    assert abs(duration-meta['video_duration_s']) < .05,(duration,meta['video_duration_s'])
    raw=TARGET.read_bytes();assert raw.find(b'moov')<raw.find(b'mdat')
    report={'source':str(SOURCE),'output':str(TARGET),'codec':codec,'frames':count,'input_frames':index+1,'export_fps':args.fps,'duration_s':duration,'source_duration_s':meta['video_duration_s'],'pose_events':len(events),'ui_trace_rows':len(traces),'synchronization':'original source PTS; exact recorded UI text/symbol/angle per source-time event; no browser/inference','interpolation':False,'invalid_positions_hidden':True,'faststart':True,'size_bytes':TARGET.stat().st_size,'samples':sample_meta,'rendered_position_status_frames':dict(pose_counts)}
    (HERE/(TARGET.stem+'_verified.json')).write_text(json.dumps(report,ensure_ascii=False,indent=2),encoding='utf-8')
    print(json.dumps({k:report[k] for k in ('frames','duration_s','codec','size_bytes','faststart')},ensure_ascii=True),flush=True)


if __name__=='__main__':main()
