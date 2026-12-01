"""Generate synchronized 4DAnyone render checkpoints and browser-ready audio."""

import argparse
import bisect
import hashlib
import json
import math
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
from fractions import Fraction

REVISION = "1b5c707cfe7c7fda19d08f37a10e1c444c3299ef"
INTERVALS = 120  # A 121-frame model spans 120 intervals in the AR renderer.


def probe(path, *options):
    args = ["ffprobe", "-v", "error", *options, "-of", "json", str(path)]
    return json.loads(subprocess.check_output(args))


def timeline(video):
    info = probe(video, "-select_streams", "v:0", "-show_frames", "-show_entries",
                 "stream=time_base:frame=best_effort_timestamp")
    frames = info.get("frames", [])
    if len(frames) <= INTERVALS:
        raise ValueError("Record at least 121 video frames with one visible person.")
    if any("best_effort_timestamp" not in frame for frame in frames):
        raise ValueError("The source video is missing frame timestamps.")
    unit = Fraction(info["streams"][0]["time_base"])
    stamps = [int(frame["best_effort_timestamp"]) * unit for frame in frames]
    if any(b <= a for a, b in zip(stamps, stamps[1:])):
        raise ValueError("The video needs strictly increasing presentation timestamps.")
    span = stamps[-1] - stamps[0]
    # Fit the whole source, including the tail, into roughly five-second clips.
    count = min(max(1, round(span / 5)), (len(frames) - 1) // INTERVALS)
    fps = (count * INTERVALS / span).limit_denominator(1001)
    if fps <= 0:
        raise ValueError("Unsupported source frame rate.")
    for i in range(count * INTERVALS + 1):
        target = stamps[0] + i / fps
        index = bisect.bisect_left(stamps, target)
        nearest = stamps[max(0, index - 1):index + 1]
        if min(abs(target - ts) for ts in nearest) > Fraction(3, 4) / fps:
            raise ValueError("A video timestamp gap exceeds the upstream sampling limit. "
                             "Encode a continuous constant-frame-rate source and retry.")
    return stamps[0], fps, count


def export_audio(video, destination, origin, duration):
    streams = probe(video, "-select_streams", "a:0", "-show_entries", "stream=index")
    cmd = ["ffmpeg", "-nostdin", "-hide_banner", "-loglevel", "error", "-n"]
    if streams.get("streams"):
        # Work in the same absolute PTS clock as the video, including a late audio start.
        audio_filter = (f"asetpts=PTS-({float(origin):.9f})/TB,"
                        "aresample=48000:async=1:first_pts=0,apad")
        cmd += ["-copyts", "-i", str(video), "-map", "0:a:0", "-af", audio_filter]
    else:
        cmd += ["-f", "lavfi", "-i", "anullsrc=r=48000:cl=stereo"]
    cmd += ["-t", f"{float(duration):.9f}", "-c:a", "aac", "-ar", "48000",
            "-ac", "2", "-b:a", "128k", "-movflags", "+faststart", str(destination)]
    subprocess.run(cmd, check=True)
    if not 0 < destination.stat().st_size < 2 * 1024 * 1024 - 256:
        raise ValueError("Audio exceeds the AR worker's 2 MiB message limit. Use a shorter clip.")
    stream = probe(destination, "-select_streams", "a:0", "-show_entries",
                   "stream=codec_name,start_time,duration")["streams"][0]
    if (stream["codec_name"] != "aac" or abs(float(stream["start_time"])) > .001
            or abs(float(stream["duration"]) - float(duration)) > .024):
        raise ValueError("The exported AAC timeline does not match the model playback clock.")


def model_duration(path, fps, steps):
    import numpy as np

    with np.load(path, allow_pickle=False) as archive:
        meta = json.loads(archive["metadata"].tobytes())
        required = {"metadata", "xyz", "time", "scale", "time_scale", "left", "right",
                    "opacity", "dc", "sh"}
        if (set(archive.files) != required or meta["format"] != "4dgs-render/1"
                or meta["step"] != steps or Fraction(str(meta["fps"])) != fps
                or not meta["cameras"]):
            raise ValueError(f"Unexpected final render checkpoint: {path}")
        times = np.asarray(meta["times"])
        if (times.shape != (INTERVALS + 1,)
                or not np.allclose(times - times[0], np.arange(INTERVALS + 1) / float(fps),
                                   rtol=0, atol=1e-5)):
            raise ValueError(f"Unexpected animation clock: {path}")
        return float(times[-1] - times[0])


def generate(args, video, origin, fps, count):
    import fcntl  # GPU generation runs on Linux. Planning also works on Windows.

    upstream = args.upstream.expanduser().resolve()
    commit = subprocess.check_output(["git", "-C", str(upstream), "rev-parse", "HEAD"],
                                     text=True).strip()
    if commit != REVISION:
        raise ValueError(f"Use the 4DAnyone revision documented in generation/README.md: {REVISION}")
    output = args.output.expanduser().resolve()
    if output.exists():
        raise FileExistsError(f"Choose an unused output directory: {output}")
    output.parent.mkdir(parents=True, exist_ok=True)
    with video.open("rb") as reader:
        source_hash = hashlib.file_digest(reader, "sha256").hexdigest()
    recipe = {"source_sha256": source_hash, "upstream": REVISION, "views": args.views,
              "steps": args.steps, "fps": str(fps), "segments": count}
    work_root = args.work_dir or output.with_name(output.name + ".work")
    recipe_id = hashlib.sha256(json.dumps(recipe, sort_keys=True).encode()).hexdigest()
    work = work_root.expanduser().resolve() / recipe_id
    work.mkdir(parents=True, exist_ok=True)
    # Coordinate retries using the same work directory while publishing only finished assets.
    with (work / ".lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        with tempfile.TemporaryDirectory(dir=output.parent, prefix=".yunhai-") as temp:
            ready = Path(temp) / "delivery"
            ready.mkdir()
            total = 0.0
            duration = count * INTERVALS / fps
            export_audio(video, ready / "yunhai_audio.m4a", origin, duration)
            for i in range(count):
                name = f"segment_{i + 1:02d}"
                segment = work / name
                views = segment / "multiview"
                reconstruction = segment / "reconstruction"
                print(f"[{i + 1}/{count}] {name}", flush=True)
                if not (views / "metadata.json").is_file():
                    subprocess.run(
                        [sys.executable, "inference.py", f"--video_path={video}",
                         f"--output_dir={views}", f"--views_per_layer={args.views}",
                         "--layer_pitches=[15]", "--attention_backend=sdpa",
                         f"--target_fps={fps}", f"--start_time={float(i * INTERVALS / fps):.12f}"],
                        cwd=upstream, check=True)
                subprocess.run(
                    [sys.executable, "reconstruct.py", f"--data_dir={views}",
                     f"--output_dir={reconstruction}", f"--steps={args.steps}"],
                    cwd=upstream, check=True)
                model = reconstruction / "checkpoints" / "latest.npz"
                total += model_duration(model, fps, args.steps)
                (ready / name).mkdir()
                shutil.copyfile(model, ready / name / "yunhai_4dgs.npz")
            if not math.isclose(total, float(duration), rel_tol=1e-6):
                raise ValueError("Source and reconstructed animation durations disagree.")
            ready.rename(output)
    print(f"AR assets: {output}\nWork files: {work}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("video", type=Path, help="source video with one visible person")
    parser.add_argument("--output", type=Path, help="new directory for the AR assets")
    parser.add_argument("--work-dir", type=Path, help="cache for multiview and reconstruction outputs")
    parser.add_argument("--upstream", type=Path, default=Path(os.environ.get(
        "YUNHAI_4DANYONE_ROOT", "~/.local/share/yunhai-3d/4DAnyone")))
    parser.add_argument("--views", type=int, default=24, help="views on the camera ring (multiple of 6)")
    parser.add_argument("--steps", type=int, default=100000)
    parser.add_argument("--plan", action="store_true", help="inspect source timing without a GPU")
    args = parser.parse_args()
    if args.steps <= 0 or args.views <= 0 or args.views % 6:
        parser.error("--steps must be positive and --views must be a positive multiple of six")
    if not args.plan and not args.output:
        parser.error("supply --output for generation")
    video = args.video.expanduser().resolve()
    origin, fps, count = timeline(video)
    print(f"{count} segment(s), 121 frames each, {fps} FPS, "
          f"{float(count * INTERVALS / fps):.4f} seconds of animation", flush=True)
    if not args.plan:
        generate(args, video, origin, fps, count)


if __name__ == "__main__":
    try:
        main()
    except (ValueError, OSError, subprocess.CalledProcessError) as error:
        sys.exit(str(error))
