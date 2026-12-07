"""Server-side source selection for the single full-duplex IVAS session."""

import asyncio
from array import array
import base64
import json
import math
import struct
import subprocess
from urllib.parse import parse_qs

from spatial_audio import FRONT, RtpAudio, SAMPLES


AUDIO_PATH = "/yunhai-audio/v1"
RTP_FORMAT = {"codec": "IVAS", "mode": "ISM", "pt": 96, "clock": 16000, "ptime": 20}
FRAME_BYTES = SAMPLES * 2
SILENCE = bytes(FRAME_BYTES)
MAX_BUFFER = 4 * 1024 * 1024


def session_key(url):
    key = parse_qs(url.query).get("audioSession", [""])[0]
    return key if len(key) == 32 and all(char in "0123456789abcdef" for char in key) else None


def decode_opening_audio(path, duration):
    return subprocess.run(
        ["ffmpeg", "-nostdin", "-v", "error", "-i", str(path), "-map", "0:a:0",
         "-t", str(duration), "-ac", "1", "-ar", "48000", "-f", "s16le", "pipe:1"],
        check=True, capture_output=True,
    ).stdout


class Microphone:
    def __init__(self):
        # 48 kHz mono to 16 kHz. Filter before decimation, retaining history per stream.
        taps = []
        for index in range(49):
            offset = index - 24
            sinc = math.sin(math.tau * 7000 / 48000 * offset) / (math.pi * offset) if offset else 14000 / 48000
            taps.append(sinc * (0.54 - 0.46 * math.cos(math.tau * index / 48)))
        self.taps = tuple(tap / sum(taps) for tap in taps)
        self.history = [0] * 48
        self.previous = None

    def decode(self, codec, packet):
        if len(packet) < 12:
            raise ValueError("Missing RTP header")
        sequence, stamp, ssrc = struct.unpack_from("!HII", packet, 2)
        if self.previous is not None:
            prior_sequence, prior_stamp, prior_ssrc = self.previous
            if (ssrc != prior_ssrc or sequence != (prior_sequence + 1) & 0xffff
                    or stamp != (prior_stamp + 320) & 0xffffffff):
                raise ValueError("Discontinuous microphone RTP stream")
        pcm = codec.decode(packet)
        self.previous = sequence, stamp, ssrc
        samples = self.history + list(pcm)
        self.history = samples[-48:]
        reduced = (
            max(-32768, min(32767, round(sum(samples[start + i] * tap for i, tap in enumerate(self.taps)))))
            for start in range(0, SAMPLES, 3)
        )
        return struct.pack("<320h", *reduced)


class AvatarAudio:
    def __init__(self, opening, pose):
        self.opening = opening
        self.pose = pose
        self.opening_offset = 0
        self.opening_started = False
        self.opening_finished = not opening
        self.reply = None
        self.pcm = bytearray()
        self.previous = 0
        self.done = False
        self.tail = 0
        self.events = []

    def append(self, response, audio, rate):
        if not isinstance(response, str) or not response or rate != 24000:
            raise ValueError("Expected a 24 kHz reply with a response ID")
        data = base64.b64decode(audio, validate=True)
        if len(data) % 2 or len(self.pcm) + len(data) * 2 > MAX_BUFFER:
            raise ValueError("Invalid or oversized reply audio")
        if self.reply != response:
            if self.reply or self.opening_started:
                self.events.append({"type": "yunhai.audio.clear"})
            self.opening_finished = True
            self.opening_started = False
            pose = self.pose()
            if pose is not None:
                pose.opening_claimed = True
            self.reply = response
            self.pcm.clear()
            self.previous = 0
            self.done = False
            self.tail = 0
            self.events.append({"type": "yunhai.audio.source", "source": "reply", "responseId": response})
        self.pcm.extend(self.up_sample(data))

    def up_sample(self, data):
        result = array("h")
        for (current,) in struct.iter_unpack("<h", data):
            result.extend(((self.previous + current) // 2, current))
            self.previous = current
        return result.tobytes()

    def finish(self, response):
        if self.reply == response:
            self.done = True
            self.tail = 3

    def clear(self):
        if self.reply or self.opening_started:
            self.events.append({"type": "yunhai.audio.clear"})
            self.opening_started = False
            self.opening_finished = True
            self.reply = None
            self.pcm.clear()
            self.done = False
            self.tail = 0

    def next_frame(self):
        if self.reply is not None:
            if len(self.pcm) >= FRAME_BYTES or self.done and self.pcm:
                frame = bytes(self.pcm[:FRAME_BYTES])
                del self.pcm[:FRAME_BYTES]
                return frame.ljust(FRAME_BYTES, b"\0")
            if self.done and self.tail:
                self.tail -= 1
                return SILENCE
            if self.done:
                self.events.append({"type": "yunhai.audio.done", "responseId": self.reply})
                self.reply = None
                self.done = False
            return None
        if self.opening_finished:
            return None
        pose = self.pose()
        if self.opening_started and pose is None:
            self.clear()
            return None
        if not self.opening_started:
            if pose is None or not pose.anchored():
                return None
            if pose.opening_claimed:
                self.opening_finished = True
                return None
            pose.opening_claimed = True
            self.events.append({"type": "yunhai.audio.source", "source": "opening"})
            self.opening_started = True
        offset = self.opening_offset
        end = min(len(self.opening), offset + FRAME_BYTES)
        if offset < end:
            self.opening_offset = end
            return self.opening[offset:end].ljust(FRAME_BYTES, b"\0")
        if offset < len(self.opening) + FRAME_BYTES * 3:
            self.opening_offset += FRAME_BYTES
            return SILENCE
        self.opening_finished = True
        self.opening_started = False
        self.events.append({"type": "yunhai.audio.done"})
        return None

    def direction(self):
        pose = self.pose()
        return pose.direction() if pose is not None else FRONT


async def serve_audio(socket, codec, opening, pose):
    rtp = RtpAudio(codec)
    mic = Microphone()
    avatar = AvatarAudio(opening, pose)

    async def playout():
        clock = asyncio.get_running_loop()
        next_frame = clock.time()
        while True:
            await asyncio.sleep(max(0, next_frame - clock.time()))
            now = clock.time()
            next_frame = next_frame + 0.02 if next_frame + 0.02 > now else now + 0.02
            frame = avatar.next_frame()
            events, avatar.events = avatar.events, []
            for event in events:
                await socket.send(json.dumps(event))
            if frame is not None:
                await socket.send(rtp.encode(frame, avatar.direction()))

    async def receive():
        async for packet in socket:
            if isinstance(packet, bytes):
                pcm = mic.decode(rtp, packet)
                await socket.send(json.dumps({"type": "mic.pcm", "audio": base64.b64encode(pcm).decode()}))
                continue
            event = json.loads(packet)
            if event["type"] == "reply.audio":
                avatar.append(event["responseId"], event["audio"], event["sampleRate"])
            elif event["type"] == "reply.done":
                avatar.finish(event["responseId"])
            elif event["type"] == "reply.clear":
                avatar.clear()
            else:
                raise ValueError("Invalid worker audio message")

    try:
        await socket.send(json.dumps({"type": "yunhai.audio.ready", **RTP_FORMAT}))
        async with asyncio.TaskGroup() as group:
            player = group.create_task(playout())
            try:
                await receive()
            finally:
                player.cancel()
    finally:
        rtp.close()
