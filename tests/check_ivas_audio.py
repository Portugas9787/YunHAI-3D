"""Check both IVAS directions and the server-side source switch."""

import argparse
import base64
import ctypes
import math
from pathlib import Path
import struct
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "services" / "guide" / "yunhai_ar"))
from audio_session import AvatarAudio, Microphone
from spatial_audio import FRONT, SAMPLES, AvatarPose, IvasCodec, RtpAudio, mouth_position


def camera(x, y=1.485, z=0.0):
    return [[1, 0, 0, x], [0, -1, 0, y], [0, 0, -1, z], [0, 0, 0, 1]]


def tone(samples, rate, index):
    return struct.pack(f"<{samples}h", *(int(11000 * math.sin(math.tau * 1000 * (index * samples + n) / rate))
                                        for n in range(samples)))


def check(library, output, microphone_packets):
    assert mouth_position(camera(0, z=2), 1.485) == (0, 0, 2)
    assert mouth_position(camera(2), 1.485) == (90, 0, 2)
    assert mouth_position(camera(-2), 1.485) == (-90, 0, 2)
    assert mouth_position(camera(0, y=0, z=2), 1.485)[1] > 0
    codec = IvasCodec(library)
    codec.lib.yunhai_decoder_open.argtypes = ()
    codec.lib.yunhai_decoder_open.restype = ctypes.c_void_p
    decoder = codec.lib.yunhai_decoder_open()
    assert decoder
    pose = AvatarPose(1.65)
    audio = RtpAudio(codec)
    opening = b"".join(tone(960, 48000, index) for index in range(35))
    avatar = AvatarAudio(opening, lambda: pose)
    microphone = Microphone()
    pcm = (ctypes.c_int16 * (SAMPLES * 2))()
    captured, talker_energy = [], []
    previous = None
    try:
        assert avatar.next_frame() is None
        for x in (2, -2):
            energy = [0, 0]
            for index in range(35):
                pose.update_pose(camera(x))
                if x < 0:
                    avatar.append("qwen-reply", base64.b64encode(tone(480, 24000, index)), 24000)
                frame = avatar.next_frame()
                assert frame is not None
                rtp = audio.encode(frame, avatar.direction())
                assert rtp[:2] == b"\x80\x60"
                sequence, stamp, ssrc = struct.unpack_from("!HII", rtp, 2)
                if previous:
                    assert sequence == (previous[0] + 1) & 0xFFFF
                    assert stamp == (previous[1] + 320) & 0xFFFFFFFF
                    assert ssrc == previous[2]
                previous = sequence, stamp, ssrc
                packet = (ctypes.c_uint8 * len(rtp)).from_buffer_copy(rtp)
                assert codec.lib.yunhai_decode(decoder, packet, len(packet), pcm) == SAMPLES
                if index > 8:
                    for channel in range(2):
                        energy[channel] += sum(sample * sample for sample in pcm[channel::2])
                captured.append(struct.pack("!H", len(rtp)) + rtp)
            talker_energy.append(energy)
        assert [event["type"] for event in avatar.events] == [
            "yunhai.audio.source", "yunhai.audio.clear", "yunhai.audio.source",
        ]
        assert [event.get("source") for event in avatar.events] == ["opening", None, "reply"]
        avatar.finish("qwen-reply")
        assert all(not any(avatar.next_frame()) for _ in range(3))
        assert avatar.next_frame() is None
        assert avatar.events[-1] == {"type": "yunhai.audio.done", "responseId": "qwen-reply"}
        assert avatar.next_frame() is None
        if microphone_packets:
            capture = microphone_packets.read_bytes()
            uplink = []
            while capture:
                (size,) = struct.unpack_from("!H", capture)
                uplink.append(capture[2:2 + size])
                capture = capture[2 + size:]
        else:
            uplink = [audio.encode(tone(960, 48000, index), FRONT) for index in range(12)]
        decoded = [microphone.decode(audio, packet) for packet in uplink]
        assert len(decoded) == 12 and all(len(frame) == 640 for frame in decoded)
        assert max(abs(sample) for frame in decoded[5:] for (sample,) in struct.iter_unpack("<h", frame)) > 500
    finally:
        codec.lib.yunhai_decoder_close(decoder)
        audio.close()
    left, right = talker_energy
    assert left[0] > left[1] > 0 and right[1] > right[0] > 0, talker_energy
    if output:
        output.write_bytes(b"".join(captured))
    print(f"IVAS microphone decode, continuous RTP source switch and binaural output passed. L/R ratios: "
          f"left source {left[0] / left[1]:.2f}, right source {right[0] / right[1]:.2f}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("library", type=Path)
    parser.add_argument("--packets", type=Path, help="Write packets for the WASM decoder test")
    parser.add_argument("--microphone-packets", type=Path, help="Verify packets from the WASM encoder")
    args = parser.parse_args()
    check(args.library, args.packets, args.microphone_packets)
