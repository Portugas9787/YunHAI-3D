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
import webbrowser

import av
import numpy as np
from PIL import Image


HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
WORK = ROOT / ".cache"
from phone_pair_tools.map_store import read_map, resolve_video
from phone_pair_tools.navigation_session import read_clip, register_clip, serve_or_reuse, session_key, video_catalog
from phone_pair_tools.resident_tracker import ReplayWorkers, ResidentTracker
from phone_pair_tools.route_guidance import RouteGuidance
from phone_pair_tools.video_preview import prepare_preview, serve_mp4


def load_display_map(reference):
    raw = reference.coordinates.read_bytes()
    layout = json.loads(raw)
    route_file = reference.directory / "fixed_route.json"
    if not route_file.is_file():
        return layout, None
    try:
        route = json.loads(route_file.read_bytes())
        frozen = (reference.directory / "frozen.json").read_bytes()
        if (route["map_frozen_sha256"] != hashlib.sha256(frozen).hexdigest()
                or route["map_coordinates_sha256"] != hashlib.sha256(raw).hexdigest()):
            raise ValueError("路线版本与地图坐标不匹配")
        if route["reference"] != "native_first_to_last":
            raise ValueError("未知的起终点类型")
        RouteGuidance(route)
        layout["fixed_path"] = route["path_relative_xy"]
        if route.get("mode") == "demonstration":
            layout["route_mode"] = "demonstration"
            layout["conflict_indices"] = route["evidence"]["conflict_path_indices"]
    except (OSError, ValueError, KeyError, TypeError) as exc:
        layout["guidance_error"] = f"固定路线未加载。{exc}"
        return layout, None
    return layout, route


def load_plan_image(directory, route, size):
    """Read the optional plain grid only when it belongs to this map and route."""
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
    parser.add_argument("--port", type=int, help="显式指定端口将启动独立服务，0 表示由系统选择")
    parser.add_argument("--limit", type=float, default=0, help="可选的测试时长，单位为秒")
    args = parser.parse_args()
    if not math.isfinite(args.limit) or args.limit<0:
        parser.error("--limit 必须是大于等于零的有限秒数。")
    video = args.clip or args.video
    if video is None:
        try:
            video = resolve_video("1")
        except argparse.ArgumentTypeError as exc:
            parser.error(str(exc))
    try:
        reference = read_map(args.map)
        layout, route = load_display_map(reference)
    except (ValueError, OSError, KeyError) as exc:
        parser.error(f"无法加载参考地图。{exc}")
    plan_image = load_plan_image(reference.directory, route, layout["size"])
    if plan_image is not None:
        layout["plan_image"] = "/plan.png"
    try:
        timeline = video_timeline(video)
    except (av.FFmpegError, OSError, IndexError):
        timeline = {}
    html = (HERE / "index.html").read_bytes()
    basis, origin = np.array(layout["basis"]), np.array(layout["origin"])
    fingerprint = session_key(reference, Path(__file__).resolve())
    registry = WORK/"navigation_sessions"
    clips = registry/"clips"
    first_clip = register_clip(clips,video,args.limit,timeline)
    prepared_media = {}
    def make_worker():
        return ResidentTracker(
            [sys.executable, "-X", "utf8", "-u", str(HERE / "tracker" / "online.py"), "--resident",
             "--map", str(reference.directory), "--model", str(reference.model),
             "--bank", str(reference.bank), "--mode", reference.mode, *reference.extra_args],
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
                selected, choices = video_catalog(ROOT, Path(source["path"]))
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
            try:
                guide = RouteGuidance(route) if route is not None else None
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
                        pending = b""
                        while True:
                            part = data.readline()
                            if not part:
                                if finished.done():
                                    break
                                time.sleep(.008)
                                continue
                            pending += part
                            if not pending.endswith(b"\n"):
                                continue
                            raw = pending.rstrip()
                            pending = b""
                            row = json.loads(raw)
                            if row["event"] == "start":
                                delay = row.get("start_at",time.perf_counter())-time.perf_counter()
                                send(event("start", source=row["source"], run_id=run_id,
                                           source_zero_ms=(time.time()+delay)*1000.))
                            elif row["event"] == "eof":
                                end_record = raw
                                break
                            elif guide is not None and row["event"] == "pose":
                                xy = forward = None
                                if row["valid"]:
                                    xy = basis @ (np.array([row["cx"], row["cy"], row["cz"]]) - origin)
                                    forward = basis @ [row["fx"], row["fy"], row["fz"]]
                                elif "heading_only_fx" in row:
                                    forward = basis @ [row["heading_only_fx"], row["heading_only_fy"], row["heading_only_fz"]]
                                row["guide"] = guide.update(row["time"], xy, forward, heading_only=xy is None and forward is not None)
                                send(json.dumps(row, separators=(",", ":"), allow_nan=False).encode())
                            else:
                                send(raw)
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
            if connected and end_record:
                try:
                    send(end_record)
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
            webbrowser.open(play_url,new=1)
            return
        url = play_url if open_window else address
        print(url, flush=True)
        print(f"输入 {video.name} · 参考地图 {reference.reference} · Ctrl+C 结束。", flush=True)
        try:
            workers.warm.preload()
            if open_window:
                webbrowser.open(url, new=1)
            while worker.is_alive():
                worker.join(.3)
        except KeyboardInterrupt:
            pass


if __name__ == "__main__":
    main()
