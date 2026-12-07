"""Encode the avatar as one listener-relative IVAS object."""

import ctypes
import math
import secrets
from time import monotonic


SAMPLES = 960
PACKET_CAPACITY = 512
FRONT = (0.0, 0.0, 1.0)


def mouth_position(camera_to_world, height):
    # The AR anchor is between the avatar's feet, with +Y up. The camera's
    # local axes are right, down, forward. IVAS azimuth is positive to the left.
    delta = [0.0, height, 0.0]
    for axis in range(3):
        delta[axis] -= camera_to_world[axis][3]
    right, down, forward = (
        sum(camera_to_world[row][column] * delta[row] for row in range(3))
        for column in range(3)
    )
    distance = math.hypot(right, down, forward)
    if not math.isfinite(distance) or distance < 1e-6:
        return FRONT
    return (
        math.degrees(math.atan2(-right, forward)),
        math.degrees(math.atan2(-down, math.hypot(right, forward))),
        min(15.75, max(0.25, distance)),
    )


class IvasCodec:
    def __init__(self, library):
        self.lib = ctypes.CDLL(str(library.resolve()))
        self.lib.yunhai_encoder_open.argtypes = (ctypes.c_uint32, ctypes.c_uint16)
        self.lib.yunhai_encoder_open.restype = ctypes.c_void_p
        self.lib.yunhai_encoder_close.argtypes = (ctypes.c_void_p,)
        self.lib.yunhai_encoder_close.restype = None
        self.lib.yunhai_encode.argtypes = (
            ctypes.c_void_p, ctypes.POINTER(ctypes.c_int16), ctypes.c_float,
            ctypes.c_float, ctypes.c_float, ctypes.POINTER(ctypes.c_uint8), ctypes.c_size_t,
        )
        self.lib.yunhai_encode.restype = ctypes.c_int
        self.lib.yunhai_decoder_open_mono.argtypes = ()
        self.lib.yunhai_decoder_open_mono.restype = ctypes.c_void_p
        self.lib.yunhai_decoder_close.argtypes = (ctypes.c_void_p,)
        self.lib.yunhai_decoder_close.restype = None
        self.lib.yunhai_decode.argtypes = (
            ctypes.c_void_p, ctypes.POINTER(ctypes.c_uint8), ctypes.c_size_t,
            ctypes.POINTER(ctypes.c_int16),
        )
        self.lib.yunhai_decode.restype = ctypes.c_int
        handle = self.open()
        self.lib.yunhai_encoder_close(handle)

    def open(self):
        handle = self.lib.yunhai_encoder_open(secrets.randbits(32), secrets.randbits(16))
        if not handle:
            raise RuntimeError("Could not initialize the IVAS encoder")
        return handle


class AvatarPose:
    def __init__(self, person_height):
        self.mouth_height = person_height * 0.90
        self.opening_claimed = False
        self.clear_pose()

    def clear_pose(self):
        self.latest = FRONT, float("-inf")

    def update_pose(self, camera_to_world):
        self.latest = mouth_position(camera_to_world, self.mouth_height), monotonic()

    def direction(self):
        pose, stamp = self.latest
        return pose if monotonic() - stamp <= 0.5 else FRONT

    def anchored(self):
        return monotonic() - self.latest[1] <= 0.5


class RtpAudio:
    def __init__(self, codec):
        self.codec = codec
        self.encoder = codec.open()
        self.decoder = codec.lib.yunhai_decoder_open_mono()
        if not self.decoder:
            codec.lib.yunhai_encoder_close(self.encoder)
            raise RuntimeError("Could not initialize the IVAS input decoder")

    def encode(self, frame, direction):
        if len(frame) != SAMPLES * 2:
            raise ValueError("Invalid PCM frame length")
        pcm = (ctypes.c_int16 * SAMPLES).from_buffer_copy(frame)
        output = (ctypes.c_uint8 * PACKET_CAPACITY)()
        size = self.codec.lib.yunhai_encode(self.encoder, pcm, *direction, output, len(output))
        if size <= 0:
            raise RuntimeError("IVAS encoding failed")
        return bytes(output[:size])

    def decode(self, rtp):
        if not 12 <= len(rtp) <= PACKET_CAPACITY:
            raise ValueError("Invalid RTP packet size")
        packet = (ctypes.c_uint8 * len(rtp)).from_buffer_copy(rtp)
        pcm = (ctypes.c_int16 * SAMPLES)()
        if self.codec.lib.yunhai_decode(self.decoder, packet, len(packet), pcm) != SAMPLES:
            raise ValueError("Invalid IVAS RTP packet")
        return pcm

    def close(self):
        self.codec.lib.yunhai_encoder_close(self.encoder)
        self.codec.lib.yunhai_decoder_close(self.decoder)
