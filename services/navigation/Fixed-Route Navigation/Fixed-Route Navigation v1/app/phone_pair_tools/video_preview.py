"""Cache a silent browser video with one timestamp-preserving frame per source camera frame."""
from contextlib import contextmanager
from fractions import Fraction
import errno
import hashlib
import json
import os
from pathlib import Path
import re
import tempfile
import time

import av
from av.video.reformatter import VideoReformatter
import numpy as np

TIMESCALE = 90000
SCHEMA = b"camera-h264-640-v1\0"


def _encode(source, movie):
    ticks = []
    with av.open(str(source)) as input_file, av.open(str(movie), "w", format="mp4",
                                                     options={"movflags": "+faststart"}) as output:
        stream = input_file.streams.video[0]
        stream.codec_context.thread_count = 2
        rate = stream.average_rate or stream.guessed_rate or Fraction(30, 1)
        encoder = output.add_stream("libx264", rate=rate)
        encoder.codec_context.thread_count = 2
        encoder.pix_fmt = "yuv420p"
        encoder.options = {"preset": "ultrafast", "crf": "21", "tune": "zerolatency"}
        encoder.time_base = encoder.codec_context.time_base = Fraction(1, TIMESCALE)
        scaler = VideoReformatter()
        for frame in input_file.decode(stream):
            if frame.pts is None:
                raise ValueError("视频帧缺少时间戳")
            if not ticks:
                first_pts = frame.pts
                turns = round(frame.rotation / 90) % 4
                factor = min(1., 640 / max(frame.width, frame.height))
                width = max(2, 2 * round(frame.width * factor / 2))
                height = max(2, 2 * round(frame.height * factor / 2))
                encoder.width, encoder.height = (height, width) if turns % 2 else (width, height)
            stamp = round((frame.pts - first_pts) * stream.time_base * TIMESCALE)
            if ticks and stamp <= ticks[-1]:
                raise ValueError("视频时间戳无法生成逐帧预览")
            if turns:
                small = scaler.reformat(frame, width=width, height=height, format="rgb24")
                rotated = np.ascontiguousarray(np.rot90(small.to_ndarray(), turns))
                image = av.VideoFrame.from_ndarray(rotated, format="rgb24").reformat(format="yuv420p")
            else:
                image = scaler.reformat(frame, width=width, height=height, format="yuv420p")
            image.pts, image.time_base = stamp, Fraction(1, TIMESCALE)
            for packet in encoder.encode(image):
                output.mux(packet)
            ticks.append(stamp)
        if not ticks:
            raise ValueError("视频中没有可播放的画面")
        for packet in encoder.encode():
            output.mux(packet)
    return ticks


@contextmanager
def _writer(directory):
    directory.mkdir(parents=True, exist_ok=True)
    with (directory / "writer.lock").open("a+b") as handle:
        if os.name == "nt":
            import msvcrt
            if not handle.tell():
                handle.write(b"0")
                handle.flush()
            handle.seek(0)
            while True:
                try:
                    msvcrt.locking(handle.fileno(), msvcrt.LK_NBLCK, 1)
                    break
                except OSError as exc:
                    if exc.errno not in (errno.EACCES, errno.EAGAIN, errno.EDEADLK):
                        raise
                    time.sleep(.2)
        else:
            import fcntl
            fcntl.flock(handle, fcntl.LOCK_EX)
        yield


def _cached_preview(folder):
    try:
        movie = folder / "camera.mp4"
        info = json.loads((folder / "frames.json").read_bytes())
        if info["bytes"] == movie.stat().st_size and info["ticks"]:
            return movie, info["ticks"]
    except (OSError, ValueError, KeyError, TypeError):
        pass
    return None


def prepare_preview(path, cache_dir, *, bundled=None):
    """A stable content key lets different windows and later sessions reuse the same file."""
    source = Path(path)
    original = source.stat()
    key = hashlib.sha256(SCHEMA)
    with source.open("rb") as src:
        for chunk in iter(lambda: src.read(1024 * 1024), b""):
            key.update(chunk)
    content_id = key.hexdigest()
    if bundled is not None:
        ready = _cached_preview(Path(bundled) / content_id)
        if ready is not None:
            return ready
    folder = Path(cache_dir) / content_id
    movie, manifest = folder / "camera.mp4", folder / "frames.json"
    cached = _cached_preview(folder)
    if cached is not None:
        return cached
    with _writer(folder):
        cached = _cached_preview(folder)
        if cached is not None:
            return cached
        with tempfile.TemporaryDirectory(dir=folder) as work:
            pending = Path(work) / "camera.mp4"
            times = _encode(source, pending)
            current = source.stat()
            if (current.st_size,current.st_mtime_ns)!=(original.st_size,original.st_mtime_ns):
                raise ValueError("生成预览时原视频已更换，请重新选择")
            table = Path(work) / "frames.json"
            table.write_text(json.dumps({"bytes": pending.stat().st_size, "ticks": times},
                                        separators=(",", ":")), encoding="utf-8")
            os.replace(pending, movie)
            os.replace(table, manifest)
        return movie, times


def serve_mp4(handler, movie):
    """Serve single byte ranges, including the metadata and seeks requested by media elements."""
    size = movie.stat().st_size
    start, end = 0, size - 1
    value = handler.headers.get("Range")
    if value:
        match = re.fullmatch(r"bytes=(\d*)-(\d*)", value)
        if match and any(match.groups()):
            lo, hi = match.groups()
            if lo:
                start = int(lo)
                end = min(end, int(hi)) if hi else end
            else:
                start = max(0, size - int(hi))
        else:
            start = size
        if start > end:
            handler.send_response(416)
            handler.send_header("Content-Range", f"bytes */{size}")
            handler.send_header("Content-Length", "0")
            handler.end_headers()
            return
    handler.send_response(206 if value else 200)
    handler.send_header("Content-Type", "video/mp4")
    handler.send_header("Accept-Ranges", "bytes")
    handler.send_header("Content-Length", str(end - start + 1))
    if value:
        handler.send_header("Content-Range", f"bytes {start}-{end}/{size}")
    handler.end_headers()
    with movie.open("rb") as src:
        src.seek(start)
        left = end - start + 1
        try:
            while left:
                data = src.read(min(left, 256*1024))
                if not data:
                    break
                handler.wfile.write(data)
                left -= len(data)
        except (BrokenPipeError, ConnectionResetError, ConnectionAbortedError):
            pass
