"""Show the growing route and camera image from a time-paced localization run."""
from concurrent.futures import wait
from contextlib import ExitStack
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from io import BytesIO
from pathlib import Path
from urllib.parse import parse_qs, urlsplit
import argparse
import hashlib
import json
import math
import re
import struct
import sys
import threading
import time
import uuid

import av
import numpy as np
from PIL import Image


HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
WORK = ROOT / ".cache"
from phone_pair_tools.map_store import read_map, resolve_video
from phone_pair_tools.navigation_session import (
    open_navigation_window, read_clip, register_clip, serve_or_reuse, session_key, video_catalog,
)
from phone_pair_tools.resident_tracker import ReplayWorkers, ResidentTracker
from phone_pair_tools.route_guidance import RouteGuidance
from phone_pair_tools.global_guidance import GlobalGuidance
from phone_pair_tools.navigation_continuity import NavigationContinuity
from phone_pair_tools.video_preview import prepare_preview, serve_mp4


class LatestPoseEvents:
    """Select the newest complete measurement in each available pose burst."""

    def __init__(self):
        self.pending = b""
        self.observed = self.selected = self.coalesced = 0

    def summary(self):
        return dict(policy="latest_measured_pose", observed_pose_updates=self.observed,
                    selected_pose_updates=self.selected, coalesced_pose_updates=self.coalesced)

    def feed(self, chunk):
        complete = (self.pending + chunk).split(b"\n")
        self.pending = complete.pop()
        records = []
        latest = None
        skipped = 0

        def flush_pose():
            if latest is not None:
                self.selected += 1
                latest["server_delivery"] = dict(
                    policy="latest_measured_pose", coalesced_pose_updates=skipped,
                    coalesced_pose_updates_total=self.coalesced,
                    selected_pose_updates_total=self.selected)
                records.append(latest)

        for raw in complete:
            if not raw.strip():
                continue
            row = json.loads(raw)
            if row["event"] == "pose":
                self.observed += 1
                if latest is not None:
                    skipped += 1
                    self.coalesced += 1
                latest = row
            else:
                # Lifecycle events must not pass an earlier final measurement.
                flush_pose()
                latest = None
                skipped = 0
                records.append(row)
        flush_pose()
        return records

    def finish(self):
        if self.pending.strip():
            raise ValueError("incomplete final pose-stream record")


def follow_pose_events(data, finished, delivery):
    """Drain available bytes before expensive guidance; never modify the audit file."""
    while True:
        # Read after observing completion so a just-written final pose cannot be lost.
        ended = finished.done()
        chunk = data.read()
        if chunk:
            yield from delivery.feed(chunk)
        elif ended:
            delivery.finish()
            return
        else:
            time.sleep(.008)


def continuation_controller_arguments(guide, continuity):
    """Continue ordinary raw segments without guessing a reviewed coordinate."""
    if not getattr(guide, 'uses_reviewed_channels', False):
        return {}
    point = guide.controller_xy
    previous = continuity.saved_plan or {}
    current = guide.plan or {}
    previous_is_raw = (previous.get('guidance_frame_id') == 'raw' or
                       (previous and 'guidance_frame_id' not in previous and
                        'reviewed_channel_id' not in previous))
    if (point is None and previous_is_raw
            and not current.get('reachable')
            and current.get('reason') in ('off_network_start', 'ambiguous_start')):
        # The saved controller is still in measured map coordinates. Its usual
        # age, motion, corridor and segment-end gates remain authoritative.
        return {}
    return {'controller_xy': point}


def load_display_map(reference):
    raw = reference.coordinates.read_bytes()
    layout = json.loads(raw)
    graph_file = reference.directory / "route_graph.json"
    if graph_file.is_file():
        graph = json.loads(graph_file.read_bytes())
        for key, data in (("map_coordinates_sha256", raw),
                          ("map_frozen_sha256", (reference.directory / "frozen.json").read_bytes())):
            if graph.get(key) != hashlib.sha256(data).hexdigest():
                raise ValueError("路网版本与定位地图不匹配")
        from phone_pair_tools.global_graph import plan_route
        from phone_pair_tools.channel_geometry import derive_channel_geometry
        passage_file = reference.directory / "reviewed_passages.json"
        if passage_file.is_file():
            passage_overlay = json.loads(passage_file.read_bytes())
            base_review = graph.get('reviewed_channels')
            required = {'passage_match_edges', 'approach_passages', 'goal_area_nodes'}
            optional = {'confirmed_areas', 'arrival_area'}
            if (not base_review or passage_overlay.pop('geometry_sha256', None) != base_review.get('geometry_sha256')
                    or not required <= passage_overlay.keys() <= required | optional):
                raise ValueError("通道路网标注与当前地图不匹配")
            graph['reviewed_channels'] = dict(base_review, **passage_overlay)
        if graph.get('reviewed_channels') is not None:
            from phone_pair_tools.reviewed_channels import ReviewedChannels
            # Reviewed identity is map-bound. A prior cached drawing must not
            # put the duplicate roads back when the planning layer merges them.
            graph['display_geometry'] = ReviewedChannels(graph).display_geometry(derive_channel_geometry(graph))
        elif not graph.get('display_geometry'):
            graph['display_geometry'] = derive_channel_geometry(graph)
        start = next((n for n in graph['nodes'] if n['id'] == graph.get('start_node_id')), graph['nodes'][0])
        plan = plan_route(graph, current_time_s=start['time_s'])
        if not graph.get('navigation_enabled', True):
            plan.update(reachable=False, reason='map_invalid', path_relative_xy=[], cost=None, chosen_edges=[])
        layout['route_graph'] = dict(nodes=[{k: n[k] for k in ('id', 'xy')} for n in graph['nodes']],
                                     edges=graph['edges'])
        if graph.get('display_geometry'):
            layout['route_graph']['display_geometry'] = graph['display_geometry']
        layout['fixed_path'] = plan.get('path_relative_xy', [])
        layout['route_mode'] = 'global_walked_network'
        layout['geometry_status'] = graph.get('geometry_status', 'passed')
        layout['geometry_error'] = graph.get('geometry_error', '')
        layout['partial_coverage'] = bool(graph.get('partial_coverage', False))
        layout['global_goal'] = next(n['xy'] for n in graph['nodes'] if n['id'] == graph['default_goal_node_id'])
        layout['initial_plan'] = plan
        return layout, graph
    raise ValueError("缺少全局路网 route_graph.json；请先完成全局建图，或用固定路线版本运行原地图。")


def load_plan_image(directory, route, size):
    """Read a clean point-cloud background only in this frozen map's coordinates."""
    if route is None:
        return None
    try:
        data = (directory / "planning_background.png").read_bytes()
        with Image.open(BytesIO(data)) as image:
            if (image.format != "PNG" or image.size != (size, size)
                    or any(image.info.get(key) != route[key] for key in
                           ("map_frozen_sha256", "map_coordinates_sha256"))):
                return None
            image.verify()
        return data
    except (OSError, ValueError, SyntaxError):
        return None


def load_display_assets(reference):
    """Global roads and their optional clean image share one verified projection."""
    layout, route = load_display_map(reference)
    plan_image = load_plan_image(reference.directory, route, layout['size'])
    layout.pop('plan_image', None)
    if plan_image is not None:
        layout['plan_image'] = '/plan.png'
    return layout, route, plan_image


def video_timeline(video):
    """Read container metadata once; avoid decoding a second camera stream."""
    with av.open(str(video)) as source:
        stream = source.streams.video[0]
        data = {}
        if stream.duration and stream.time_base and stream.duration > 0:
            data["video_duration_s"] = float(stream.duration * stream.time_base)
        if stream.frames > 0:
            data["video_frames"] = stream.frames
        return data


def rgb_packets(path, finished):
    """Follow the one-frame mailbox. Each packet is length, frame number, source PTS and JPEG."""
    previous = None
    while True:
        ended = finished.is_set()
        try:
            stamp = path.stat().st_mtime_ns
            if stamp != previous:
                image = path.read_bytes()
                if image[:4] != b"\xff\xd8\xff\xfe":
                    raise ValueError("预览帧缺少来源时间。")
                comment_end = 4 + int.from_bytes(image[4:6], "big")
                fields = dict(item.split("=", 1) for item in image[6:comment_end].decode("ascii").split())
                yield struct.pack("!IId",len(image),int(fields["frame"]),float(fields["time"])), image
                previous = stamp
        except (FileNotFoundError, PermissionError):
            pass
        if ended:
            break
        finished.wait(.005)


def main(*, open_window=False):
    parser = argparse.ArgumentParser(description="按原速输入手机视频，在本机浏览器中显示行走轨迹。")
    clip = parser.add_mutually_exclusive_group()
    clip.add_argument("clip", type=resolve_video, nargs="?", metavar="视频编号或文件", help='例如 4 或 "Video 1.mp4"')
    clip.add_argument("--video", type=resolve_video, metavar="视频编号或文件")
    parser.add_argument("--map", type=Path, metavar="地图目录", help="指定导航地图目录，默认使用随附地图")
    parser.add_argument("--query-calibration", type=Path, help="独立查询相机标定JSON，默认使用地图内query_camera.json")
    parser.add_argument("--port", type=int, help="显式指定端口将启动独立服务，0 表示由系统选择")
    parser.add_argument("--limit", type=float, default=0, help="可选的测试时长，单位为秒")
    args = parser.parse_args()
    if not math.isfinite(args.limit) or args.limit<0:
        parser.error("--limit 必须是大于等于零的有限秒数。")
    video = args.clip or args.video
    if video is None:
        try:
            video = resolve_video("route_sample1")
        except argparse.ArgumentTypeError as exc:
            parser.error(str(exc))
    try:
        reference = read_map(args.map)
        layout, route, plan_image = load_display_assets(reference)
    except (ValueError, OSError, KeyError) as exc:
        parser.error(f"无法加载参考地图。{exc}")
    try:
        timeline = video_timeline(video)
    except (av.FFmpegError, OSError, IndexError):
        timeline = {}
    html = (HERE / "index.html").read_bytes()
    basis, origin = np.array(layout["basis"]), np.array(layout["origin"])
    try:
        fingerprint = session_key(reference, Path(__file__).resolve(),query_calibration=args.query_calibration)
    except OSError as exc:
        parser.error(f"无法读取查询相机标定：{exc}")
    query_args = [] if args.query_calibration is None else ["--query-calibration",str(args.query_calibration.resolve())]
    registry = WORK/"navigation_sessions"
    clips = registry/"clips"
    first_clip = register_clip(clips,video,args.limit,timeline)
    prepared_media = {}
    def make_worker():
        return ResidentTracker(
            [sys.executable, "-X", "utf8", "-u", str(HERE / "tracker" / "online.py"), "--resident",
             "--map", str(reference.directory), "--model", str(reference.model),
             "--bank", str(reference.bank), "--mode", reference.mode, *reference.extra_args, *query_args],
            ROOT, WORK / "servers" / uuid.uuid4().hex / "tracker.log",
        )
    workers = ReplayWorkers(make_worker)

    class Handler(BaseHTTPRequestHandler):
        def reply(self, data, media_type, status=200):
            self.send_response(status)
            self.send_header("Content-Type", media_type)
            self.send_header("Content-Length", str(len(data)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(data)

        def do_GET(self):
            parts = urlsplit(self.path)
            path = parts.path
            params = parse_qs(parts.query,keep_blank_values=True)
            ticket = params.get("clip",[first_clip])[0]
            if path == "/session":
                self.reply(json.dumps(dict(key=fingerprint,busy=workers.busy())).encode(), "application/json")
            elif path in ("/map.json","/events","/videos","/video","/media-info","/media"):
                try:
                    source = read_clip(clips,ticket)
                except (ValueError,OSError) as exc:
                    self.reply(json.dumps(dict(message=str(exc) if isinstance(exc,ValueError) else "视频会话或文件已失效。")).encode(), "application/json",404)
                    return
                if path=="/events":
                    self.events(source, params.get("native")==["1"] and ticket in prepared_media)
                elif path == "/media-info":
                    try:
                        if ticket not in prepared_media:
                            prepared_media[ticket] = prepare_preview(
                                Path(source["path"]), WORK / "previews", bundled=ROOT / "videos" / "previews"
                            )
                        _, ticks = prepared_media[ticket]
                        self.reply(json.dumps(dict(ticks=ticks,limit=source["limit"])).encode(),"application/json")
                    except (OSError, ValueError, RuntimeError, IndexError, av.FFmpegError) as exc:
                        self.reply(json.dumps(dict(message=str(exc))).encode(),"application/json",503)
                elif path == "/media":
                    if ticket not in prepared_media:
                        self.send_error(404)
                    else:
                        serve_mp4(self,prepared_media[ticket][0])
                elif path == "/map.json":
                    data = dict(layout,native_preview=True,**source["timeline"])
                    self.reply(json.dumps(data,separators=(",",":")).encode(),"application/json")
                else:
                    self.video_picker(path, params, ticket, source)
            elif path == "/":
                self.reply(html, "text/html; charset=utf-8")
            elif path == "/map.png":
                self.reply(reference.background.read_bytes(), "image/png")
            elif path == "/plan.png" and plan_image is not None:
                self.reply(plan_image, "image/png")
            elif path == "/ready":
                try:
                    retry = parse_qs(urlsplit(self.path).query).get("retry") == ["1"]
                    info = workers.warm.preload(retry=retry).result()
                    self.reply(json.dumps(info).encode(), "application/json")
                except RuntimeError as exc:
                    self.reply(json.dumps(dict(message=str(exc))).encode(), "application/json", 503)
            elif match := re.fullmatch(r"/camera/([0-9a-f]{32})", path):
                frame = WORK / "live_runs" / match[1] / "preview.jpg"
                ended = workers.preview_event(match[1])
                if ended is None:
                    if not frame.is_file() or not frame.with_name("results.json").is_file():
                        self.send_error(410)
                        return
                    ended = threading.Event()
                    ended.set()   # A short walk can end before its camera request arrives.
                self.send_response(200)
                self.send_header("Content-Type", "application/octet-stream")
                self.send_header("Cache-Control", "no-store")
                self.end_headers()
                try:
                    frame.with_name("native-preview").unlink(missing_ok=True)
                    for header,image in rgb_packets(frame,ended):
                        self.wfile.write(header + image)
                except (BrokenPipeError, ConnectionResetError, ConnectionAbortedError):
                    pass
            elif match := re.fullmatch(r"/preview/([0-9a-f]{32})\.jpg", path):
                frame = WORK / "live_runs" / match[1] / "preview.jpg"
                try:
                    image = frame.read_bytes()
                except (FileNotFoundError, PermissionError):
                    self.reply(b"", "image/jpeg", 204)
                    return
                self.reply(image, "image/jpeg")
            else:
                self.send_error(404)

        def log_message(self, fmt, *args):
            if not self.path.startswith("/preview/"):
                super().log_message(fmt, *args)

        def video_picker(self, path, params, ticket, source):
            try:
                fixed_videos = (ROOT.parent.parent / "Fixed-Route Navigation" /
                                "Fixed-Route Navigation v1" / "videos")
                selected, choices = video_catalog(ROOT, Path(source["path"]),
                                                 extra_directories=[fixed_videos])
                if path == "/videos":
                    result = dict(selected=selected, videos=[dict(id=key, name=name)
                                  for key, (name, _) in choices.items()])
                else:
                    key = params.get("id", [""])[0]
                    if key not in choices:
                        self.reply(json.dumps(dict(message="所选视频已不在列表中，请重新选择。")).encode(),
                                   "application/json", 404)
                        return
                    name, video_path = choices[key]
                    if key == selected:
                        timeline, token = source["timeline"], ticket
                    else:
                        timeline = video_timeline(video_path)
                        token = register_clip(clips, video_path, source["limit"], timeline)
                    result = dict(clip=token, name=name, **timeline)
            except (OSError, av.FFmpegError, IndexError):
                self.reply(json.dumps(dict(message="无法读取录像，请检查文件或选择其他视频。")).encode(),
                           "application/json", 422)
                return
            self.reply(json.dumps(result, ensure_ascii=False).encode(), "application/json; charset=utf-8")

        def events(self,source,native=False):
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream; charset=utf-8")
            self.send_header("Cache-Control", "no-store")
            self.end_headers()

            def send(record):
                self.wfile.write(b"data: " + record + b"\n\n")
                self.wfile.flush()

            def event(kind, **fields):
                return json.dumps({"event": kind, **fields}, ensure_ascii=False).encode("utf-8")

            try:
                with workers.acquire() as (run_id, tracker):
                    # A tab can close while a second worker is still loading.
                    ready = tracker.preload(retry=True)
                    while not ready.done():
                        if wait([ready], timeout=.5).done:
                            break
                        self.wfile.write(b": loading\n\n")
                        self.wfile.flush()
                    ready.result()
                    self.stream_walk(source,send,event,tracker,run_id,native)
            except (BrokenPipeError,ConnectionResetError,ConnectionAbortedError):
                pass
            except (ValueError,OSError,RuntimeError) as exc:
                send(event("error",message=str(exc)))

        def stream_walk(self,source,send,event,tracker,run_id,native):
            run = WORK / "live_runs" / run_id
            finished = None
            connected = True
            end_record = None
            delivery = LatestPoseEvents()
            emitted_poses = 0
            reached_eof = False
            try:
                guide = (GlobalGuidance(route) if layout.get('route_graph') else RouteGuidance(route)) if route is not None else None
                continuity = (NavigationContinuity(cell_width=guide.cell,
                              max_position_step=2*route['config']['max_snap_distance'])
                              if isinstance(guide, GlobalGuidance) else None)
                run.mkdir(parents=True)
                if native:
                    (run/"native-preview").touch()
                stream = run / "poses.jsonl"
                finished = tracker.run(dict(cmd="run", run_id=run_id, video=source["path"], limit=source["limit"],
                                            out=str(run / "results.csv"), live_jsonl=str(stream),
                                            preview_file=str(run / "preview.jpg")))
                while not stream.exists() and not finished.done():
                    time.sleep(.008)
                if stream.exists():
                    with stream.open("rb") as data:
                        for row in follow_pose_events(data, finished, delivery):
                            if row["event"] == "start":
                                delay = row.get("start_at",time.perf_counter())-time.perf_counter()
                                send(event("start", source=row["source"], run_id=run_id, native_preview=native,
                                           source_zero_ms=(time.time()+delay)*1000.,
                                           server_delivery_policy="latest_measured_pose"))
                            elif row["event"] == "eof":
                                reached_eof = True
                                end_record = json.dumps(row).encode()
                                break
                            elif row["event"] == "pose":
                                if guide is not None:
                                    xy = forward = None
                                    if row["valid"]:
                                        xy = basis @ (np.array([row["cx"], row["cy"], row["cz"]]) - origin)
                                        forward = basis @ [row["fx"], row["fy"], row["fz"]]
                                    elif "heading_only_fx" in row:
                                        forward = basis @ [row["heading_only_fx"], row["heading_only_fy"], row["heading_only_fz"]]
                                    row["guide"] = guide.update(row["time"], xy, forward, heading_only=xy is None and forward is not None)
                                    if isinstance(guide, GlobalGuidance) and guide.changed_plan is not None:
                                        row['planned_route'] = guide.changed_plan
                                    if continuity is not None:
                                        controller_args = continuation_controller_arguments(guide, continuity)
                                        row['navigation_display'] = continuity.update(
                                            row['time'], row['guide'], xy, forward,
                                            plan=guide.plan, route_controller=guide.guide,
                                            plan_changed=guide.changed_plan is not None, **controller_args)
                                        if continuity.changed_route is not None:
                                            row['display_route'] = continuity.changed_route
                                send(json.dumps(row, separators=(",", ":"), allow_nan=False).encode())
                                emitted_poses += 1
                            else:
                                send(json.dumps(row, separators=(",", ":")).encode())
                finished.result()
                if not end_record:
                    end_record = event("error", message="定位未正常结束")
            except (BrokenPipeError, ConnectionResetError, ConnectionAbortedError):
                connected = False
            except (OSError, ValueError, RuntimeError) as exc:
                end_record = event("error", message=f"定位程序无法继续运行。{exc}")
            finally:
                if finished is not None and not finished.done():
                    if not connected:
                        tracker.interrupt(run_id)
                    wait([finished])
                report = dict(delivery.summary(), emitted_pose_updates=emitted_poses,
                              tracker_eof_received=reached_eof, client_connected=connected)
                try:
                    (run / "server_delivery.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
                except OSError:
                    pass
            if connected and end_record:
                try:
                    terminal = json.loads(end_record)
                    terminal["server_delivery"] = report
                    send(json.dumps(terminal, separators=(",", ":")).encode())
                except (BrokenPipeError, ConnectionResetError, ConnectionAbortedError):
                    pass

    port = args.port if args.port is not None else (0 if open_window else 8765)
    allow_reuse = open_window and args.port is None
    def bind():
        return ThreadingHTTPServer(("127.0.0.1",port), Handler)
    with ExitStack() as cleanup:
        cleanup.callback(workers.close)
        actual,existing,worker = cleanup.enter_context(
            serve_or_reuse(registry,fingerprint,allow_reuse,bind,first_clip))
        address = f"http://127.0.0.1:{actual}/"
        play_url = address + f"?clip={first_clip}&play=1&window={uuid.uuid4().hex}"
        if existing:
            print(f"{play_url}\n已连接现有地图，正在新窗口打开 {video.name}。",flush=True)
            open_navigation_window(play_url)
            return
        url = play_url if open_window else address
        print(url, flush=True)
        print(f"输入 {video.name} · 参考地图 {reference.reference} · Ctrl+C 结束。", flush=True)
        try:
            workers.warm.preload()
            if open_window:
                open_navigation_window(url)
            while worker.is_alive():
                worker.join(.3)
        except KeyboardInterrupt:
            pass


if __name__ == "__main__":
    main()
