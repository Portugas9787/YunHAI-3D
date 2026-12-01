"""CPU regression checks using generated video and audio."""

import json
from fractions import Fraction
from pathlib import Path
import subprocess
import tempfile
import unittest

import numpy as np

from generate import export_audio, model_duration, timeline


class TimelineTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.folder = Path(self.temp.name)

    def video(self, seconds, audio=False):
        target = self.folder / "source.mkv"
        cmd = ["ffmpeg", "-loglevel", "error", "-f", "lavfi", "-i",
               f"color=size=32x32:rate=24:duration={seconds}"]
        if audio:
            cmd += ["-itsoffset", "1", "-f", "lavfi", "-i", "sine=frequency=440:duration=3",
                    "-c:a", "pcm_s16le"]
        subprocess.run([*cmd, "-c:v", "ffv1", str(target)], check=True)
        return target

    def test_two_segments_with_tail_and_delayed_sound(self):
        video = self.video(11, audio=True)
        origin, fps, count = timeline(video)
        self.assertEqual(count, 2)
        span = count * 120 / fps
        self.assertAlmostEqual(float(span), 263 / 24, places=3)
        target = self.folder / "track.m4a"
        export_audio(video, target, origin, span)
        pcm = subprocess.check_output(["ffmpeg", "-v", "error", "-i", str(target),
                                       "-ac", "1", "-ar", "8000", "-f", "s16le", "-"])
        samples = np.frombuffer(pcm, dtype="<i2")
        self.assertLess(np.max(np.abs(samples[:6000])), 10)
        self.assertGreater(np.max(np.abs(samples[10000:16000])), 200)
        self.assertLess(np.max(np.abs(samples[40000:48000])), 10)

    def test_silent_video_and_frame_minimum(self):
        video = self.video(6)
        origin, fps, count = timeline(video)
        self.assertEqual(count, 1)
        export_audio(video, self.folder / "track.m4a", origin, 120 / fps)
        video.unlink()
        with self.assertRaisesRegex(ValueError, "121"):
            timeline(self.video(1))

    def test_render_checkpoint_clock(self):
        video = self.folder / "ntsc.mp4"
        subprocess.run(["ffmpeg", "-loglevel", "error", "-f", "lavfi", "-i",
                        "color=size=32x32:rate=30000/1001", "-frames:v", "121",
                        "-c:v", "libx264", str(video)], check=True)
        _, fps, count = timeline(video)
        self.assertEqual((fps, count), (Fraction(30000, 1001), 1))
        props = dict(format="4dgs-render/1", step=1000, fps="30000/1001", cameras=[{}],
                     times=(np.arange(121) / float(fps)).tolist())
        checkpoint = self.folder / "model.npz"
        tensors = {k: np.zeros(1) for k in ("xyz", "time", "scale", "time_scale",
                                              "left", "right", "opacity", "dc", "sh")}
        np.savez(checkpoint, metadata=np.frombuffer(json.dumps(props).encode(), dtype="u1"),
                 **tensors)
        self.assertAlmostEqual(model_duration(checkpoint, fps, 1000), 4.004, places=8)
        with self.assertRaisesRegex(ValueError, "checkpoint"):
            model_duration(checkpoint, fps, 2000)


if __name__ == "__main__":
    unittest.main()
