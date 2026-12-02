"""Publish sampled reconstruction results to a local browser in a separate process."""
from functools import partial
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
from pathlib import Path
import sqlite3
import struct
import subprocess
import sys
import threading
import time


class MapPreview:
    def __init__(self, source, open_browser=True):
        # Only the newest snapshot matters. A slow browser or pipe never queues work
        # on the reconstruction thread.
        args = [sys.executable, str(Path(__file__).resolve())]
        if open_browser:
            args.append("--open")
        self.process = subprocess.Popen(
            args, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL,
            creationflags=(getattr(subprocess, "CREATE_NO_WINDOW", 0)
                           | getattr(subprocess, "BELOW_NORMAL_PRIORITY_CLASS", 0)),
        )
        self.state = {"source": source.name, "stage": "frames"}
        self.condition = threading.Condition()
        self.pending = self.state
        self.closed = False
        self.worker = threading.Thread(target=self._publish, daemon=True)
        self.worker.start()

    def update(self, stage, **fields):
        if "image" in fields:
            fields["frame_path"] = str(fields.pop("image"))
            fields["frame_version"] = fields["frame"]
        if "geometry" in fields:
            fields["geometry"] = dict(fields["geometry"], version=stage)
        if stage == "error":
            fields["failed_stage"] = self.state["stage"]
        self.state = dict(self.state, stage=stage, **fields)
        with self.condition:
            self.pending = self.state
            self.condition.notify()

    def finish(self, directory, message=""):
        fields = {"map_ready": True, "message": message, "map_path": str(directory / "reference.png"),
                  "output": str(directory)}
        if (directory / "images").is_dir() and "frame_path" in self.state:
            fields["frame_path"] = str(directory / "images" / Path(self.state["frame_path"]).name)
        if (directory / "database.db").is_file() and "feature_db" in self.state:
            fields["feature_db"] = str(directory / "database.db")
        self.update("done", **fields)

    def _publish(self):
        try:
            with self.process.stdout as output, self.process.stdin as sink:
                address = output.readline().decode("ascii").strip()
                if not address:
                    print("建图预览未能启动，终端将继续显示建图进度。", flush=True)
                    return
                print(f"建图窗口 {address}", flush=True)
                while True:
                    with self.condition:
                        self.condition.wait_for(lambda: self.closed or self.pending is not None)
                        snapshot, self.pending = self.pending, None
                        if snapshot is None:
                            break
                    sink.write((json.dumps(snapshot, separators=(",", ":")) + "\n").encode("ascii"))
                    sink.flush()
        except (OSError, ValueError):
            pass  # Preview is optional, even if the browser service exits early.

    def close(self):
        with self.condition:
            self.closed = True
            self.condition.notify()
        self.worker.join(timeout=.5)


def sample_image_features(database, image):
    """Read already-extracted SIFT coordinates for this exact frame in the viewer."""
    query = """SELECT k.cols, substr(k.data, 1, 12288), c.width, c.height
               FROM images i JOIN keypoints k USING(image_id) JOIN cameras c USING(camera_id)
               WHERE i.name = ?"""
    try:
        db = sqlite3.connect(Path(database).as_uri() + "?mode=ro", uri=True, timeout=0)
        try:
            row = db.execute(query, (Path(image).name,)).fetchone()
        finally:
            db.close()
    except (OSError, ValueError, sqlite3.Error):
        return []
    if not row:
        return []
    columns, data, width, height = row
    if columns not in (2, 4, 6) or not data or not width or not height:
        return []
    record = struct.Struct("<ff" + "x" * (4 * (columns - 2)))
    cells = {}
    for x, y in record.iter_unpack(data[:len(data) // record.size * record.size]):
        u, v = x / width, y / height
        if 0 <= u < 1 and 0 <= v < 1:
            cells.setdefault((int(u * 9), int(v * 6)), [round(u, 5), round(v, 5)])
    return list(cells.values())


class Display:
    def __init__(self):
        self.lock = threading.Lock()
        self.state = b'{"stage":"frames"}'
        self.frames = {}
        self.map_path = None
        self.eof = threading.Event()

    def read_updates(self):
        snapshot = {}
        feature_version, feature_points = None, []
        try:
            for line in sys.stdin.buffer:
                snapshot = json.loads(line)
                image = snapshot.pop("frame_path", None)
                map_path = snapshot.pop("map_path", None)
                database = snapshot.pop("feature_db", None)
                version = snapshot.get("frame_version")
                if database and image and version != feature_version:
                    feature_points = sample_image_features(database, image)
                    if feature_points or snapshot.get("stage") == "done":
                        feature_version = version
                if feature_points and version == feature_version:
                    snapshot["features"] = {"frame_version": version, "points": feature_points}
                jpeg = None
                if image and version not in self.frames:
                    try:
                        jpeg = Path(image).read_bytes()
                    except OSError:
                        pass
                with self.lock:
                    if jpeg:
                        self.frames[version] = jpeg
                        if len(self.frames) > 3:
                            del self.frames[next(iter(self.frames))]
                    if version not in self.frames:
                        snapshot.pop("frame_version", None)
                    if map_path:
                        self.map_path = Path(map_path)
                    self.state = json.dumps(snapshot, separators=(",", ":")).encode("ascii")
        finally:
            if snapshot.get("stage") not in ("done", "error"):
                snapshot.update(failed_stage=snapshot.get("stage"), stage="error", message="建图进程已退出。")
                with self.lock:
                    self.state = json.dumps(snapshot).encode("ascii")
            self.eof.set()


class Handler(BaseHTTPRequestHandler):
    def __init__(self, *args, display, **kwargs):
        self.display = display
        super().__init__(*args, **kwargs)

    def do_GET(self):
        url = self.path.partition("?")[0]
        mime, data = "", None
        if url == "/":
            mime, data = "text/html; charset=utf-8", Path(__file__).with_suffix(".html").read_bytes()
        elif url == "/state":
            with self.display.lock:
                mime, data = "application/json", self.display.state
        elif url.startswith("/frame/") and url.endswith(".jpg") and url[7:-4].isdigit():
            with self.display.lock:
                mime, data = "image/jpeg", self.display.frames.get(int(url[7:-4]))
        elif url == "/map.png" and self.display.map_path:
            try:
                mime, data = "image/png", self.display.map_path.read_bytes()
            except OSError:
                pass
        if data is None:
            self.send_error(404)
            return
        self.send_response(200)
        self.send_header("Content-Type", mime)
        self.send_header("Content-Length", str(len(data)))
        self.send_header("Cache-Control", "private, max-age=600" if url.startswith("/frame/") else "no-store")
        self.end_headers()
        try:
            self.wfile.write(data)
        except OSError:
            pass

    def log_message(self, *args):
        pass


def serve():
    display = Display()
    with ThreadingHTTPServer(("127.0.0.1", 0), partial(Handler, display=display)) as server:
        address = f"http://127.0.0.1:{server.server_port}/"
        print(address, flush=True)
        threading.Thread(target=display.read_updates, daemon=True).start()
        if "--open" in sys.argv:
            import webbrowser
            threading.Thread(target=webbrowser.open, args=(address,), daemon=True).start()
        # Keep the final image accessible to a background tab after map.py exits.
        server.timeout = 1
        while not display.eof.is_set():
            server.handle_request()
        deadline = time.monotonic() + 60
        while time.monotonic() < deadline:
            server.handle_request()


if __name__ == "__main__":
    serve()
