"""Exercise a running AR worker with a synthetic frame or an indoor camera clip."""

import argparse
from collections import Counter
import json
import math
import struct
from urllib.parse import urlsplit

import cv2
import numpy as np
from websockets.sync.client import connect


def frames(video, limit):
    if not video:
        yield 1.0, np.full((360, 640, 3), 96, dtype=np.uint8)
        return
    capture = cv2.VideoCapture(video)
    try:
        fps = capture.get(cv2.CAP_PROP_FPS)
        if not capture.isOpened() or not math.isfinite(fps) or fps <= 0:
            raise ValueError("Cannot read video or its frame rate")
        for index in range(limit):
            success, image = capture.read()
            if not success:
                break
            yield 1.0 + index / fps, cv2.resize(image, (640, 360))
    finally:
        capture.release()


def check(args):
    states = Counter()
    rendered = 0
    audio_bytes = 0
    host = urlsplit(args.url).hostname
    options = {"proxy": None} if host in {"localhost", "127.0.0.1", "::1"} else {}
    with connect(args.url, open_timeout=15, max_size=4 * 1024 * 1024, **options) as socket:
        for stamp, image in frames(args.video, args.frames):
            success, jpeg = cv2.imencode(".jpg", image)
            if not success:
                raise ValueError("JPEG encoding failed")
            gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
            socket.send(struct.pack("<dI", stamp, jpeg.size) + jpeg.tobytes() + gray.tobytes())
            while True:
                packet = socket.recv(timeout=45)
                size, = struct.unpack_from("<I", packet)
                meta = json.loads(packet[4:4 + size])
                media = packet[4 + size:]
                if meta.get("kind") == "audio":
                    audio_bytes += len(media)
                    continue
                decoded = cv2.imdecode(np.frombuffer(media, np.uint8), cv2.IMREAD_COLOR)
                if decoded is None or decoded.shape != image.shape or meta["timestamp_s"] != stamp:
                    raise ValueError("Worker returned an invalid video frame")
                states[meta["state"]] += 1
                rendered += int(meta.get("animation_segment") is not None)
                break
    print(json.dumps({"frames": sum(states.values()), "states": dict(states),
                      "avatar_frames": rendered, "audio_bytes": audio_bytes}))
    if not states or (args.require_avatar and rendered == 0):
        raise SystemExit("Expected video or avatar frames were missing")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--url", default="ws://127.0.0.1:8766/yunhai-ar/v1")
    parser.add_argument("--video", help="Short 16:9 camera clip showing textured ground and lateral movement")
    parser.add_argument("--frames", type=int, default=150)
    parser.add_argument("--require-avatar", action="store_true")
    check(parser.parse_args())
