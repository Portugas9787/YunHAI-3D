"""Keep the map matcher for one navigation server alive between playbacks."""
from concurrent.futures import Future
from contextlib import contextmanager, suppress
from pathlib import Path
import uuid
import json
import subprocess
import threading


class ResidentTracker:
    def __init__(self, command, cwd, log_path):
        self.command = command
        self.cwd = cwd
        self.log_path = Path(log_path)
        self.lock = threading.Lock()
        self.ready = None
        self.process = None
        self.pending = None
        self.closed = False

    def preload(self, *, retry=False):
        with self.lock:
            if self.closed:
                raise RuntimeError("定位服务已关闭")
            if self.ready is not None:
                if not (retry and self.ready.done() and self.ready.exception() is not None):
                    return self.ready
            self.ready = Future()
            try:
                self.log_path.parent.mkdir(parents=True, exist_ok=True)
                with self.log_path.open("ab") as log:
                    self.process = subprocess.Popen(
                        self.command, cwd=self.cwd, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                        stderr=log, text=True, encoding="utf-8", bufsize=1,
                    )
                threading.Thread(target=self._listen, args=(self.process,), daemon=True).start()
            except OSError as exc:
                self.ready.set_exception(RuntimeError(f"无法启动定位器。{exc}"))
            return self.ready

    def _listen(self, process):
        failure = RuntimeError(f"定位器已退出。日志位于 {self.log_path}")
        try:
            for line in process.stdout:
                record = json.loads(line)
                with self.lock:
                    if process is not self.process:
                        break
                    event = record.get("event")
                    if event == "ready" and not self.ready.done():
                        self.ready.set_result(dict(record, pid=process.pid))
                    elif event == "error" and record.get("run_id") is None:
                        raise RuntimeError(record.get("message") or str(failure))
                    elif self.pending is not None and record.get("run_id") == self.pending[0]:
                        future = self.pending[1]
                        if event == "done":
                            summary = record["summary"]
                            self.pending = None
                            future.set_result(summary)
                        elif event == "error":
                            self.pending = None
                            future.set_exception(RuntimeError(record.get("message") or str(failure)))
        except (ValueError, OSError, KeyError, RuntimeError) as exc:
            failure = RuntimeError(str(exc))
        finally:
            with self.lock:
                if process is self.process:
                    if self.ready.done():
                        self.ready = Future()
                    self.ready.set_exception(failure)
                    if self.pending is not None:
                        self.pending[1].set_exception(failure)
                        self.pending = None
                if not process.stdin.closed:
                    with suppress(BrokenPipeError):
                        process.stdin.close()
            process.stdout.close()
            process.wait()

    def run(self, request):
        ready = self.preload(retry=True)
        ready.result()
        with self.lock:
            if self.closed or self.ready is not ready:
                raise RuntimeError("定位器已退出，请重试")
            if self.pending is not None:
                raise RuntimeError("当前视频正在运行")
            future = Future()
            try:
                self.process.stdin.write(json.dumps(request, ensure_ascii=True) + "\n")
                self.process.stdin.flush()
            except OSError as exc:
                raise RuntimeError("定位器连接已关闭，请重新开始定位") from exc
            self.pending = (request["run_id"], future)
            return future

    def interrupt(self, run_id):
        """Abort just this worker's active walk if its browser has disconnected."""
        with self.lock:
            if (self.pending is not None and self.pending[0] == run_id
                    and self.process is not None and self.process.poll() is None):
                self.process.terminate()

    def close(self):
        with self.lock:
            self.closed = True
            process = self.process
            # A cold worker may be allocating large indices and cannot read EOF
            # until startup completes. Its children watch their parent's lifetime.
            if (process is not None and process.poll() is None
                    and (self.pending is not None or not self.ready.done())):
                process.terminate()
            if process is not None and not process.stdin.closed:
                with suppress(BrokenPipeError):
                    process.stdin.close()
        if process is not None:
            process.wait()


class ReplayWorkers:
    """Reuse a warm worker for sequential walks and isolate each overlapping walk."""
    def __init__(self, make_worker):
        self.make_worker = make_worker
        self.warm = make_worker()
        self.lock = threading.Lock()
        self.active = {}
        self.closed = False

    @contextmanager
    def acquire(self):
        run_id = uuid.uuid4().hex
        ended = threading.Event()
        with self.lock:
            if self.closed:
                raise RuntimeError("定位服务已关闭")
            occupied = any(worker is self.warm for worker, _ in self.active.values())
            worker = self.make_worker() if occupied else self.warm
            self.active[run_id] = (worker, ended)
        try:
            yield run_id, worker
        finally:
            ended.set()
            with self.lock:
                self.active.pop(run_id, None)
            if worker is not self.warm:
                worker.close()

    def busy(self):
        with self.lock:
            return bool(self.active)

    def preview_event(self, run_id):
        with self.lock:
            walk = self.active.get(run_id)
            return walk[1] if walk is not None else None

    def close(self):
        with self.lock:
            self.closed = True
            walks = list(self.active.items())
        for run_id, (worker, ended) in walks:
            ended.set()
            worker.interrupt(run_id)
            if worker is not self.warm:
                worker.close()
        self.warm.close()
