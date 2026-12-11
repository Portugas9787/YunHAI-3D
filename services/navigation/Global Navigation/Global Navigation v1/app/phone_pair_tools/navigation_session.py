"""Discover a running local navigation server before loading the same map again."""
from contextlib import contextmanager
from functools import lru_cache
import hashlib
from http.client import HTTPConnection, HTTPException
import json
import os
from pathlib import Path, PureWindowsPath
import re
import subprocess
import sys
import tempfile
import threading
import webbrowser


def _windows_http_browser():
    from ctypes import byref, create_unicode_buffer, windll, wintypes

    executable = create_unicode_buffer(32768)
    size = wintypes.DWORD(len(executable))
    protocol, executable_path = 0x1000, 2  # ASSOCF_IS_PROTOCOL, ASSOCSTR_EXECUTABLE
    if windll.shlwapi.AssocQueryStringW(protocol, executable_path, "http", "open",
                                       executable, byref(size)) == 0:
        return executable.value
    return ""


def open_navigation_window(url):
    # Python's Windows default launcher ignores new=1. Ask recognized default
    # browsers directly, while preserving an explicit BROWSER preference.
    if sys.platform == "win32" and not os.environ.get("BROWSER"):
        executable = _windows_http_browser()
        name = PureWindowsPath(executable).name.casefold()
        if name in {"chrome.exe", "msedge.exe", "brave.exe", "vivaldi.exe", "firefox.exe"}:
            option = "-new-window" if name == "firefox.exe" else "--new-window"
            try:
                subprocess.Popen([executable, option, url])
                return
            except OSError:
                pass
    webbrowser.open(url, new=1)


def session_key(reference, viewer, *, query_calibration=None):
    app = viewer.parent
    files = [reference.bank, reference.background, reference.coordinates,
             reference.directory / "fixed_route.json", reference.directory / "planning_background.png",
             *(Path(arg) for arg in reference.extra_args if not arg.startswith("--"))]
    def stamp(path):
        try:
            stat = path.stat()
            return [os.path.normcase(str(path.resolve())), stat.st_size, stat.st_mtime_ns]
        except FileNotFoundError:
            return [os.path.normcase(str(path.resolve())), None]
    identity = [str(sys.executable), reference.mode, [stamp(p) for p in files],
                os.path.normcase(str(reference.directory.resolve()))]
    h = hashlib.sha256(json.dumps(identity, ensure_ascii=False).encode())
    code = [viewer, app / "index.html", *sorted((app / "phone_pair_tools").glob("*.py")),
            *sorted((app / "tracker").rglob("*.py"))]
    for path in [reference.directory/"frozen.json", *code]:
        h.update(path.read_bytes())
    graph = reference.directory / "route_graph.json"
    if graph.is_file():
        h.update(graph.read_bytes())
    passages = reference.directory / "reviewed_passages.json"
    if passages.is_file():
        h.update(passages.read_bytes())
    prior = Path(query_calibration) if query_calibration is not None else reference.directory / "query_camera.json"
    if query_calibration is not None or prior.exists():
        h.update(b"query_camera\0")
        h.update(prior.read_bytes())
    return h.hexdigest()


def register_clip(directory, video, limit, timeline):
    """Freeze an authorized input file and its playback options under an opaque identifier."""
    video = video.resolve()
    stat = video.stat()
    source = dict(path=str(video), size=stat.st_size, mtime=stat.st_mtime_ns, limit=limit, timeline=timeline)
    raw = json.dumps(source, ensure_ascii=False, sort_keys=True).encode()
    token = hashlib.sha256(raw).hexdigest()
    directory.mkdir(parents=True, exist_ok=True)
    destination = directory / (token + ".json")
    if destination.is_file() and destination.read_bytes()==raw:
        return token
    with tempfile.NamedTemporaryFile(dir=directory,delete=False) as temp:
        temp.write(raw)
    try:
        os.replace(temp.name,destination)
    finally:
        Path(temp.name).unlink(missing_ok=True)
    return token


@lru_cache(maxsize=128)
def _video_digest(path, size, mtime_ns, ctime_ns):
    """Hash duplicate candidates once; file stamps invalidate replaced inputs."""
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.digest()


def video_catalog(project, selected, *, extra_directories=()):
    """List immediately available local inputs without opening any video containers."""
    video_dir = (project / "videos").resolve()
    selected = selected.resolve()
    # Preserve the active input when the same recording exists in several libraries.
    candidates = dict.fromkeys([selected])
    suffixes = {".mp4", ".mov", ".m4v", ".avi", ".mkv", ".webm", ".mts", ".m2ts"}
    for directory in dict.fromkeys([video_dir, *(Path(p).resolve() for p in extra_directories)]):
        if directory.is_dir():
            for path in sorted(directory.iterdir()):
                if path.suffix.casefold() in suffixes and path.is_file() and path.resolve().parent == directory:
                    candidates.setdefault(path.resolve(), None)

    groups = {}
    for path in candidates:
        stat = path.stat()
        groups.setdefault((path.name.casefold(), stat.st_size), []).append((path, stat))
    paths = []
    for group in groups.values():
        seen = set()
        for path, stat in group:
            if len(group) > 1:
                digest = _video_digest(path, stat.st_size, stat.st_mtime_ns, stat.st_ctime_ns)
                if digest in seen:
                    continue
                seen.add(digest)
            paths.append(path)

    def order(path):
        number = re.fullmatch(r"video\s*(\d+)", path.stem, re.IGNORECASE)
        return (number is None, int(number[1]) if number else 0,
                path.name.casefold(), str(path))

    names = {}
    for path in paths:
        label = path.name.casefold()
        names[label] = names.get(label, 0) + 1
    choices = {}
    used_labels = set()
    for path in sorted(paths, key=order):
        name = path.name
        if names[name.casefold()] > 1:
            source = "当前输入" if path == selected else path.parent.parent.name
            name = f"{name}（{source}）"
            base, count = name, 2
            while name.casefold() in used_labels:
                name = f"{base} {count}"
                count += 1
        used_labels.add(name.casefold())
        key = hashlib.sha256(os.fsencode(os.path.normcase(str(path)))).hexdigest()
        choices[key] = (name, path)
        if path == selected:
            selected_key = key
    return selected_key, choices


def read_clip(directory, token):
    if not re.fullmatch(r"[0-9a-f]{64}",token):
        raise ValueError("未知的视频会话。")
    raw = (directory / (token+".json")).read_bytes()
    if hashlib.sha256(raw).hexdigest()!=token:
        raise ValueError("视频会话记录不完整。")
    source = json.loads(raw)
    stat = Path(source["path"]).stat()
    if (source["size"],source["mtime"])!=(stat.st_size,stat.st_mtime_ns):
        raise ValueError("视频文件已更换，请重新运行导航命令。")
    return source


@contextmanager
def registry_lock(directory):
    directory.mkdir(parents=True, exist_ok=True)
    with (directory/"registry.lock").open("a+b") as handle:
        if os.name=="nt":
            import msvcrt
            if not handle.tell():
                handle.write(b"0")
                handle.flush()
            handle.seek(0)
            msvcrt.locking(handle.fileno(), msvcrt.LK_LOCK, 1)
            try:
                yield
            finally:
                handle.seek(0)
                msvcrt.locking(handle.fileno(), msvcrt.LK_UNLCK, 1)
        else:
            import fcntl
            fcntl.flock(handle, fcntl.LOCK_EX)
            try:
                yield
            finally:
                fcntl.flock(handle, fcntl.LOCK_UN)


def active_session(directory, key, clip=None):
    for marker in directory.glob("*.port"):
        port = marker.stem
        if not port.isdecimal() or not 0 < int(port) <= 65535:
            continue
        # All traffic stays on the loopback interface, ignoring proxy settings.
        conn = HTTPConnection("127.0.0.1", int(port), timeout=1.0)
        try:
            conn.request("GET", "/session" + (f"?clip={clip}" if clip else ""))
            resp = conn.getresponse()
            if resp.status == 200:
                data = json.loads(resp.read(2048))
                if isinstance(data,dict) and data.get("key")==key and type(data.get("busy")) is bool:
                    return int(port),data
        except ConnectionRefusedError:
            marker.unlink(missing_ok=True)
        except (OSError, HTTPException, UnicodeError, ValueError):
            pass
        finally:
            conn.close()
    return None


@contextmanager
def serve_or_reuse(registry, key, reuse, bind, clip=None):
    directory = registry / key
    server = worker = marker = None
    try:
        with registry_lock(directory):
            match = active_session(directory,key,clip) if reuse else None
            if match is None:
                server = bind()
                marker = directory / f"{server.server_port}.port"
                worker = threading.Thread(target=server.serve_forever,daemon=True)
                worker.start()
                marker.touch()
        if match:
            yield match[0], match[1], None
        else:
            yield server.server_port, None, worker
    finally:
        if server is not None:
            # Remove discovery before closing the socket, so a freshly reused port
            # cannot lose its registration to this owner's cleanup.
            if marker is not None:
                with registry_lock(directory):
                    marker.unlink(missing_ok=True)
            if worker is not None and worker.is_alive():
                server.shutdown()
                worker.join()
            server.server_close()
