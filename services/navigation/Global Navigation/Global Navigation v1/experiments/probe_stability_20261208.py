"""Probe one live global-navigation replay; no browser or offline guide replay.

Example (start the local server separately):
  python experiments/probe_live_navigation.py http://127.0.0.1:14705/
  python experiments/probe_live_navigation.py URL --output-dir .cache/live_probe/run1

Uses the server's default or explicitly selected catalog video. Delays measure source-clock to local HTTP
receipt, excluding browser decoding/rendering; they are not position accuracy.
"""
import argparse
from collections import Counter
from datetime import datetime, timezone
import json
import math
from pathlib import Path
import queue
import re
import shutil
import threading
import time
from urllib.error import URLError
from urllib.parse import urlsplit
from urllib.request import ProxyHandler, Request, build_opener
import uuid


ROOT = Path(__file__).resolve().parents[1]


def positive(value):
    value = float(value)
    if not math.isfinite(value) or value <= 0:
        raise argparse.ArgumentTypeError("must be a positive finite number")
    return value


def percentile(values, fraction):
    if not values:
        return None
    values = sorted(values)
    position = (len(values) - 1) * fraction
    low, high = math.floor(position), math.ceil(position)
    return values[low] + (values[high] - values[low]) * (position - low)


def receive_events(url, timeout, messages, stop):
    """Only this daemon owns the response; the caller enforces a total deadline."""
    opener = build_opener(ProxyHandler({}))
    try:
        request = Request(url, headers={"Accept": "text/event-stream"})
        with opener.open(request, timeout=timeout) as response:
            if response.headers.get_content_type() != "text/event-stream":
                raise ValueError("/events did not return text/event-stream")
            data = []
            for raw in response:
                if stop.is_set():
                    return
                line = raw.decode("utf-8").rstrip("\r\n")
                if not line:
                    if data:
                        received_ms, received_mono = time.time() * 1000, time.monotonic()
                        record = json.loads("\n".join(data))
                        messages.put(("event", record, received_ms, received_mono))
                        data = []
                elif line.startswith("data:"):
                    data.append(line[5:].lstrip(" "))
                # Ignore SSE comments/keepalives; never reconnect or restart.
            messages.put(("closed", "SSE closed before EOF", None, None))
    except Exception as error:
        messages.put(("error", f"{type(error).__name__}: {error}", None, None))


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("base_url", help="running loopback server origin; no clip/query")
    source = parser.add_mutually_exclusive_group()
    source.add_argument("--video-name", help="Exact video catalog filename")
    source.add_argument("--clip", help="Registered local clip ticket, including a test clip outside the catalog")
    parser.add_argument("--output-dir", type=Path, help="new directory for received events and report")
    parser.add_argument("--work-dir", type=Path, default=ROOT / ".cache",
                        help="server WORK directory (default: this project's .cache)")
    parser.add_argument("--startup-seconds", type=positive, default=120.,
                        help="startup allowance/read timeout (default: 120)")
    parser.add_argument("--max-seconds", type=positive,
                        help="total probe deadline; default video duration + startup allowance")
    args = parser.parse_args()
    if args.clip and not re.fullmatch(r"[0-9a-f]{64}", args.clip):
        parser.error("--clip must be a registered 64-character hexadecimal ticket")
    parts = urlsplit(args.base_url)
    if (parts.scheme != "http" or parts.hostname not in ("127.0.0.1", "localhost", "::1")
            or parts.path not in ("", "/") or parts.query or parts.fragment
            or parts.username or parts.password):
        parser.error("base_url must be an HTTP loopback origin without credentials, query, or path")
    base = args.base_url.rstrip("/")
    output = args.output_dir or ROOT / ".cache/live_probe" / (
        datetime.now().strftime("%Y%m%d-%H%M%S-") + uuid.uuid4().hex[:8])
    output.mkdir(parents=True, exist_ok=False)
    started = time.monotonic()
    deadline = started + (args.max_seconds or args.startup_seconds)
    opener = build_opener(ProxyHandler({}))
    summary = dict(base_url=base, output_dir=str(output.resolve()), status="failed",
                   measurement="source-clock to local HTTP receipt; excludes browser rendering",
                   counts_scope="received pose events only; source frames dropped by tracker are not SSE poses",
                   accuracy_claim="none; no interpolation or ground-truth comparison")
    counts, states, instructions = Counter(), Counter(), Counter()
    delays, source_zero_ms, run_id, event_started, first_start = [], None, None, None, None
    stop, messages, reader = threading.Event(), queue.Queue(), None

    def remaining():
        left = deadline - time.monotonic()
        if left <= 0:
            raise TimeoutError("total probe deadline exceeded")
        return left

    active_clip = args.clip

    def get_json(endpoint):
        if active_clip and endpoint.split("?")[0] not in ("/videos", "/video"):
            endpoint += ("&" if "?" in endpoint else "?") + "clip=" + active_clip
        with opener.open(base + endpoint, timeout=min(args.startup_seconds, remaining())) as response:
            result = json.load(response)
        remaining()
        return result

    def save(name, value):
        (output / name).write_text(json.dumps(value, ensure_ascii=False, indent=2,
                                             allow_nan=False), encoding="utf-8")

    try:
        if args.video_name:
            catalog = get_json("/videos")
            choices = [v for v in catalog["videos"] if v["name"] == args.video_name]
            if len(choices) != 1:
                raise ValueError("Expected exactly one matching catalog filename")
            selection = get_json("/video?id=" + choices[0]["id"])
            active_clip = selection["clip"]
            summary["selected_video"] = selection
        layout = get_json("/map.json")
        save("map.json", layout)
        if not layout.get("route_graph"):
            raise ValueError("target server is missing the global route_graph")
        duration = float(layout.get("video_duration_s", 0))
        if not args.max_seconds:
            if not math.isfinite(duration) or duration <= 0:
                raise ValueError("map has no valid video duration; provide --max-seconds")
            deadline = started + duration + args.startup_seconds
        summary.update(video_duration_s=duration, video_frames=layout.get("video_frames"),
                       geometry_status=layout.get("geometry_status"),
                       max_seconds=deadline - started)
        save("ready.json", get_json("/ready"))
        # server.py honors native=1 only after this clip enters prepared_media.
        media = get_json("/media-info")
        if not media.get("ticks"):
            raise ValueError("native preview preparation returned no frame timestamps")
        summary["native_preview_prepared"] = True
        summary["video_limit_s"] = media.get("limit")
        event_started = time.monotonic()
        reader = threading.Thread(target=receive_events,
                                  args=(base + "/events?native=1" + ("&clip=" + active_clip if active_clip else ""), min(args.startup_seconds, remaining()),
                                        messages, stop), daemon=True)
        reader.start()
        print(f"Listening once: {base}/events?native=1 -> {output}", flush=True)
        with (output / "received_events.jsonl").open("w", encoding="utf-8", buffering=1) as log:
            while True:
                try:
                    kind, record, received_ms, received_mono = messages.get(timeout=remaining())
                except queue.Empty as error:
                    raise TimeoutError("no EOF before total probe deadline") from error
                if kind != "event":
                    raise RuntimeError(record)
                if not isinstance(record, dict):
                    raise ValueError("SSE event is not an object")
                event = record.get("event")
                receipt = dict(received_wall_ms=received_ms,
                               received_utc=datetime.fromtimestamp(received_ms / 1000, timezone.utc).isoformat(),
                               elapsed_s=received_mono - started)
                if event == "pose" and source_zero_ms is not None:
                    delay = received_ms - source_zero_ms - float(record["time"]) * 1000
                    if not math.isfinite(delay):
                        raise ValueError("non-finite source-to-receipt delay")
                    receipt["source_delay_ms"] = delay
                    delays.append(delay)
                log.write(json.dumps(dict(record, probe_receipt=receipt), ensure_ascii=False,
                                     allow_nan=False) + "\n")
                counts[event or "missing_event"] += 1
                if event == "start":
                    if first_start is not None:
                        raise ValueError("received a second start event")
                    source_zero_ms = float(record["source_zero_ms"])
                    if not math.isfinite(source_zero_ms):
                        raise ValueError("invalid source_zero_ms")
                    run_id, first_start = record["run_id"], received_mono
                    summary.update(run_id=run_id, source=record.get("source"), source_zero_ms=source_zero_ms)
                    print(f"Started run {run_id}: {record.get('source')}", flush=True)
                elif event == "pose":
                    if first_start is None:
                        raise ValueError("pose received before start")
                    valid = bool(int(record.get("valid", 0)))
                    heading = not valid and all("heading_only_f" + axis in record for axis in "xyz")
                    counts["valid_pose" if valid else "heading_only_pose" if heading else "unlocalized_pose"] += 1
                    guide = record.get("guide") or {}
                    states[guide.get("state", "missing")] += 1
                    if guide.get("instruction"):
                        instructions[guide["instruction"]] += 1
                    if "planned_route" in record:
                        counts["planned_route_updates"] += 1
                elif event == "error":
                    raise RuntimeError("server error: " + str(record.get("message", "unspecified")))
                elif event == "eof":
                    if first_start is None:
                        raise ValueError("EOF received before start")
                    summary.update(status="ok", eof=record,
                                   request_to_eof_wall_s=received_mono - event_started,
                                   start_event_to_eof_wall_s=received_mono - first_start,
                                   probe_to_eof_wall_s=received_mono - started)
                    break
    except (OSError, ValueError, KeyError, TypeError, RuntimeError, URLError) as error:
        summary["error"] = f"{type(error).__name__}: {error}"
        print(summary["error"], flush=True)
    finally:
        stop.set()
        if reader is not None:
            reader.join(timeout=.25)
        summary.update(event_counts=dict(counts), guide_states=dict(states), instructions=dict(instructions),
                       delay_ms=dict(count=len(delays), p50=percentile(delays, .5),
                                     p95=percentile(delays, .95), max=max(delays) if delays else None),
                       total_probe_wall_s=time.monotonic() - started)
        if run_id and re.fullmatch(r"[0-9a-f]{32}", str(run_id)):
            source = args.work_dir / "live_runs" / run_id
            summary["server_run_directory"] = str(source.resolve())
            if source.is_dir():
                summary["native_preview_marker_present"] = (source / "native-preview").is_file()
                copied = output / "server_run"
                copied.mkdir()
                try:
                    summary["copied_files"] = []
                    for file in source.iterdir():
                        if file.is_file():
                            shutil.copy2(file, copied / file.name)
                            summary["copied_files"].append(file.name)
                except OSError as error:
                    summary["artifact_copy_error"] = str(error)
            else:
                summary["artifact_copy_note"] = "server run directory not present at --work-dir"
        save("summary.json", summary)
    print(json.dumps(summary, ensure_ascii=False, indent=2, allow_nan=False), flush=True)
    return 0 if summary["status"] == "ok" else 1


if __name__ == "__main__":
    raise SystemExit(main())
