"""Loopback WebSocket used by the Gateway to transform live video frames."""

import argparse
import asyncio
from collections import deque
import json
import logging
import math
import struct
from pathlib import Path
from time import perf_counter
from urllib.parse import parse_qs, urlsplit

import cv2
import numpy as np
from websockets.asyncio.server import serve
from websockets.exceptions import ConnectionClosed

from audio_session import AUDIO_PATH, decode_opening_audio, serve_audio, session_key
from ground import GroundSegmenter
from playback import guide_playback
from spatial_audio import AvatarPose, IvasCodec
from stability import CameraMotion, SceneViews
from tracker import (
    TRACK_HEIGHT, TRACK_WIDTH, OrbTracker, camera_matrix, estimate_camera_up, estimate_first_view_anchor,
    estimate_floor, first_image_pose,
    pose_from_nearby_keyframe,
)


ROUTE = "/yunhai-ar/v1"
LOG = logging.getLogger("yunhai-ar")
REPLY_TIMING = struct.Struct("<dd")


def media_packet(metadata, payload):
    description = json.dumps(metadata, separators=(",", ":"), allow_nan=False).encode()
    return struct.pack("<I", len(description)) + description + payload


class Stream:
    def __init__(self, tracker, renderer, intrinsic, camera_height, ground_segmenter, *, show_box=False, spatial=None):
        self.tracker = tracker
        self.renderer = renderer
        self.intrinsic = intrinsic
        self.camera_height = camera_height
        self.ground_segmenter = ground_segmenter
        self.show_box = show_box
        self.spatial = spatial
        self.bootstrap_frames = deque(maxlen=120)
        self.recent_poses = deque(maxlen=2)
        self.intro_start = None
        self.clear_map()
        self.last_timestamp = -math.inf
        self.sequence = 0

    def clear_map(self):
        if self.spatial is not None:
            self.spatial.clear_pose()
        self.motion = CameraMotion()
        self.reference = self.reference_stamp = self.reference_up = None
        self.reference_ground = None
        self.scene = self.foreign_since = None
        self.map_id = self.anchor = None
        self.reference_landmarks = self.recent_landmarks = None
        self.tracking_since = None
        self.next_floor_attempt = self.next_floor_log = self.next_scene_check = -math.inf
        self.next_ground_check = -math.inf
        self.next_landmarks_update = self.next_recovery_attempt = -math.inf
        self.bootstrap_frames.clear()
        self.recent_poses.clear()

    def start_map(self, gray, stamp, ground):
        self.clear_map()
        self.tracker.reset()
        self.reference, self.reference_stamp = gray.copy(), stamp
        self.reference_up = estimate_camera_up(gray, self.intrinsic)
        self.reference_ground = ground
        self.scene = SceneViews(gray)
        LOG.info("Stable reference locked at %.3fs ground_fraction=%.2f", stamp, ground.floor.mean())

    def find_ground(self, image, stamp):
        if stamp < self.next_ground_check:
            return None
        self.next_ground_check = stamp + .8
        return self.ground_segmenter(image)

    def confirmed_scene_change(self, gray, stamp):
        if not self.motion.observe(gray, stamp):
            self.foreign_since = None
            return False
        if stamp < self.next_scene_check:
            return False
        self.next_scene_check = stamp + .3
        if not self.scene.is_different(gray):
            self.foreign_since = None
            return False
        if self.foreign_since is None:
            self.foreign_since = stamp
        return stamp - self.foreign_since >= .9

    def predict_pose(self, stamp):
        if not self.recent_poses:
            return None
        recent_stamp, recent = self.recent_poses[-1]
        delay = stamp - recent_stamp
        if delay > .20:
            return None
        if len(self.recent_poses) < 2:
            return recent
        prior_stamp, prior = self.recent_poses[0]
        factor = min(delay / max(recent_stamp - prior_stamp, .02), 1.5)
        predicted = recent.copy()
        predicted[:3, 3] += factor * (recent[:3, 3] - prior[:3, 3])
        relative = recent[:3, :3] @ prior[:3, :3].T
        rotation_vector = cv2.Rodrigues(relative)[0]
        predicted[:3, :3] = cv2.Rodrigues(rotation_vector * factor)[0] @ recent[:3, :3]
        return predicted

    def recover_pose(self, gray, stamp):
        if self.anchor is None or stamp < self.next_recovery_attempt:
            return None
        self.next_recovery_attempt = stamp + .12
        for landmarks in (self.recent_landmarks, self.reference_landmarks):
            if landmarks is not None:
                recovered = first_image_pose(gray, *landmarks, self.intrinsic)
                if recovered is not None:
                    return recovered
        return None

    def track_frame(self, gray, image, stamp):
        if self.reference is None:
            if not self.motion.observe(gray, stamp):
                return self.motion.waiting_reason, None, None, 0
            ground = self.find_ground(image, stamp)
            if ground is None:
                return "waiting_floor_visibility", None, None, 0
            self.start_map(gray, stamp, ground)

        camera, map_id, inliers = self.tracker.track(gray, stamp)
        if self.anchor is None:
            self.bootstrap_frames.append((stamp, gray.copy()))
        if camera is None or (self.map_id is not None and map_id != self.map_id):
            # A failed pose or a different ORB coordinate system isn't sufficient to move the anchor.
            recovered = self.recover_pose(gray, stamp)
            if recovered is not None:
                self.foreign_since = None
                self.scene.record(gray, stamp)
                self.recent_poses.append((stamp, recovered))
                return "tracking", recovered, self.map_id, 0
            if self.confirmed_scene_change(gray, stamp):
                ground = self.find_ground(image, stamp)
                if ground is None:
                    return "waiting_floor_visibility", None, None, inliers
                LOG.info("Rebuilding after sustained loss and a stable unfamiliar scene")
                self.start_map(gray, stamp, ground)
                self.tracker.track(gray, stamp)
                self.bootstrap_frames.append((stamp, gray.copy()))
                return "mapping", None, None, 0
            if self.anchor is None:
                return "mapping", None, None, inliers
            predicted = self.predict_pose(stamp)
            if predicted is not None:
                return "predicting", predicted, self.map_id, 0
            return "lost", None, None, inliers

        self.foreign_since = None
        self.scene.record(gray, stamp)
        if self.map_id is None:
            self.tracking_since = stamp
            self.map_id = map_id
        if self.anchor is not None and stamp >= self.next_landmarks_update:
            self.next_landmarks_update = stamp + 1.5
            points, descriptors, _, _ = self.tracker.landmarks()
            if len(points) >= 30:
                self.recent_landmarks = points, descriptors
        self.recent_poses.append((stamp, camera))
        return "floor" if self.anchor is None else "tracking", camera, map_id, inliers

    def try_anchor(self, stamp):
        self.next_floor_attempt = stamp + .4
        points, descriptors, reference_pose, keyframe_stamp = self.tracker.landmarks()
        if len(points) < 30:
            return
        if abs(keyframe_stamp - self.reference_stamp) > .001:
            recovered = first_image_pose(self.reference, points, descriptors, self.intrinsic)
            if recovered is None and abs(keyframe_stamp - self.reference_stamp) <= .5:
                keyframe = next((image for pts, image in self.bootstrap_frames if pts == keyframe_stamp), None)
                if keyframe is not None:
                    recovered = pose_from_nearby_keyframe(
                        self.reference, keyframe, points, reference_pose, self.intrinsic,
                    )
            reference_pose = recovered
        if reference_pose is not None:
            self.anchor = estimate_floor(
                points, reference_pose, self.intrinsic, self.camera_height, self.reference_ground,
                camera_up=self.reference_up,
            )
            if self.anchor is None and stamp - self.tracking_since >= 1.5:
                self.anchor = estimate_first_view_anchor(
                    points, reference_pose, self.intrinsic, self.camera_height, self.reference_ground,
                    camera_up=self.reference_up,
                )
        if self.anchor is not None:
            if self.intro_start is None:
                self.intro_start = stamp
            self.reference_landmarks = points, descriptors
            self.next_landmarks_update = stamp + 1.5
            self.bootstrap_frames.clear()
            LOG.info("Floor anchored: map=%s method=%s scale=%s stable_reference=%.3fs elapsed=%.2fs landmarks=%s",
                     self.map_id, self.anchor.method, self.anchor.scale_source, self.reference_stamp,
                     stamp - self.reference_stamp, len(points))
        elif stamp >= self.next_floor_log:
            self.next_floor_log = stamp + 3.
            LOG.info("Waiting for ground: map=%s reference_pose=%s keyframe_offset=%.2fs landmarks=%s",
                     self.map_id, reference_pose is not None, keyframe_stamp - self.reference_stamp, len(points))

    def process(self, packet):
        if len(packet) < 14 or packet[12:14] != b"\xff\xd8":
            raise ValueError("Expected a timestamp, JPEG and tracking image")
        stamp, jpeg_size = struct.unpack_from("<dI", packet)
        gray_offset = 12 + jpeg_size
        gray_size = TRACK_WIDTH * TRACK_HEIGHT
        gray_end = gray_offset + gray_size
        if jpeg_size < 4 or len(packet) not in (gray_end, gray_end + REPLY_TIMING.size):
            raise ValueError("Invalid video packet size")
        if not math.isfinite(stamp) or stamp <= self.last_timestamp:
            raise ValueError("Timestamps must increase")
        reply_start, reply_end = (-1., -1.) if len(packet) == gray_end else REPLY_TIMING.unpack_from(packet, gray_end)
        if (reply_start, reply_end) != (-1., -1.) and not (
            0. <= reply_start <= stamp and (reply_end == -1. or reply_start <= reply_end <= stamp)
        ):
            raise ValueError("Invalid voice playback timestamps")
        self.last_timestamp = stamp
        image = cv2.imdecode(np.frombuffer(packet, dtype=np.uint8, count=jpeg_size, offset=12), cv2.IMREAD_COLOR)
        if image is None or image.shape[0] > 720 or image.shape[1] > 1280:
            raise ValueError("Expected a valid frame no larger than 1280 by 720")
        gray = np.frombuffer(packet, dtype=np.uint8, count=gray_size, offset=gray_offset).reshape(TRACK_HEIGHT, TRACK_WIDTH)
        start = perf_counter()
        state, camera, map_id, inliers = self.track_frame(gray, image, stamp)
        tracked_at = perf_counter()
        clip, playback, pose = None, None, camera
        if camera is not None:
            if self.anchor is None and stamp >= self.next_floor_attempt:
                self.try_anchor(stamp)
            if self.anchor is not None:
                pose = self.anchor.camera_pose(camera)
                if self.spatial is not None:
                    self.spatial.update_pose(pose)
                height, width = image.shape[:2]
                k = np.diag([width / TRACK_WIDTH, height / TRACK_HEIGHT, 1.]) @ self.intrinsic
                playback = guide_playback(stamp, self.renderer.duration, self.intro_start, reply_start, reply_end)
                image, clip = self.renderer.compose(image, pose, k, playback["position_s"])
                if self.show_box:
                    self.renderer.draw_box(image, pose, k)
                if state != "predicting":
                    state = "tracking"
        rendered_at = perf_counter()
        encoded, jpeg = cv2.imencode(".jpg", image, [cv2.IMWRITE_JPEG_QUALITY, 84])
        if not encoded:
            raise RuntimeError("Frame encoding failed")
        metadata = {
            "frame_id": self.sequence, "timestamp_s": stamp, "state": state, "map_id": map_id,
            "inliers": inliers, "animation_segment": None if clip is None else clip + 1,
            "playback": playback, "stable_reference_s": self.reference_stamp,
            "camera_to_world": None if pose is None else pose.tolist(),
            "anchor_method": None if self.anchor is None else self.anchor.method,
            "scale_source": None if self.anchor is None else self.anchor.scale_source,
            "world_units": None if pose is None else (
                "meters_table_75cm" if self.anchor and self.anchor.scale_source == "table_75cm"
                else "meters_assumed_camera_height" if self.anchor else "slam_units"
            ),
            "tracking_ms": round((tracked_at - start) * 1000, 1),
            "render_and_anchor_ms": round((rendered_at - tracked_at) * 1000, 1),
            "processing_ms": round((perf_counter() - start) * 1000, 1),
        }
        self.sequence += 1
        return media_packet(metadata, jpeg.tobytes())


async def run(args):
    from renderer import YunhaiRenderer
    codec = IvasCodec(args.ivas_library) if args.ivas_library else None

    audio = args.audio or args.model[0].parent.parent / "yunhai_audio.m4a"
    soundtrack_packet = None
    if args.audio or audio.is_file():
        soundtrack = audio.read_bytes()
        if not 0 < len(soundtrack) < 2 * 1024 * 1024 - 256:
            raise ValueError(f"Expected a non-empty soundtrack under 2 MiB: {audio}")
        soundtrack_packet = media_packet({"kind": "audio", "reply_timing": True}, soundtrack)
    cv2.setNumThreads(2)
    ground_segmenter = GroundSegmenter(args.scene_model)
    k = camera_matrix(args.focal_factor)
    tracker = OrbTracker(args.orb_host, args.vocabulary, k)
    active = False
    poses = {}
    audio_connections = set()
    try:
        renderer = YunhaiRenderer(args.model, args.person_height)
        renderer.warm(k)
        opening = decode_opening_audio(audio, renderer.duration) if codec and soundtrack_packet else b""

        async def client(socket):
            nonlocal active
            url = urlsplit(socket.request.path)
            key = session_key(url)
            if url.path == AUDIO_PATH and codec and key:
                if key in audio_connections:
                    await socket.close(4003, "Audio session busy")
                    return
                audio_connections.add(key)
                try:
                    await serve_audio(socket, codec, opening, lambda: poses.get(key))
                except Exception:
                    LOG.exception("IVAS audio session failed")
                    await socket.close(1011, "IVAS audio session failed")
                finally:
                    audio_connections.remove(key)
                return
            if url.path != ROUTE:
                await socket.close(1008, "Unknown path")
                return
            if active:
                await socket.close(4003, "AR stream busy")
                return
            active = True
            spatial = AvatarPose(args.person_height) if codec and key else None
            if spatial is not None:
                poses[key] = spatial
            stream = Stream(tracker, renderer, k, args.camera_height, ground_segmenter,
                            show_box=parse_qs(url.query).get("debug_bbox") == ["1"], spatial=spatial)
            LOG.info("Guide stream connected")
            try:
                if soundtrack_packet is not None and spatial is None:
                    await socket.send(soundtrack_packet)
                async for packet in socket:
                    if not isinstance(packet, bytes):
                        raise ValueError("Expected binary AR media")
                    # Shield the work so a disconnect cannot race a native tracker reset.
                    task = asyncio.create_task(asyncio.to_thread(stream.process, packet))
                    try:
                        response = await asyncio.shield(task)
                    except asyncio.CancelledError:
                        await task
                        raise
                    await socket.send(response)
            except ConnectionClosed:
                pass
            except ValueError:
                await socket.close(1008, "Invalid AR media")
            except Exception:
                LOG.exception("Guide frame processing failed")
                await socket.close(1011, "Guide processing failed")
            finally:
                if spatial is not None:
                    poses.pop(key, None)
                active = False
                LOG.info("Guide stream closed frames=%s", stream.sequence)

        async with serve(client, "127.0.0.1", args.port, max_size=1_000_000, max_queue=1, compression=None):
            LOG.info("Guide ready on ws://127.0.0.1:%s%s", args.port, ROUTE)
            await asyncio.Future()
    finally:
        tracker.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--orb-host", type=Path, required=True)
    parser.add_argument("--vocabulary", type=Path, required=True)
    parser.add_argument("--model", type=Path, nargs="+", required=True)
    parser.add_argument("--audio", type=Path, help="Soundtrack file, defaults to yunhai_audio.m4a alongside the model segments")
    parser.add_argument("--ivas-library", type=Path, help="Optional native IVAS encoding bridge")
    parser.add_argument("--port", type=int, default=8766)
    parser.add_argument("--focal-factor", type=float, default=.90)
    parser.add_argument("--camera-height", type=float, default=1.50)
    parser.add_argument("--scene-model", type=Path, default=Path.home() / "yunhai-ar-runtime" / "scene-segformer")
    parser.add_argument("--person-height", type=float, default=1.65)
    args = parser.parse_args()
    if any(not math.isfinite(number) or number <= 0 for number in (args.camera_height, args.person_height, args.focal_factor)):
        parser.error("Heights and focal factor must be positive finite numbers")
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    try:
        asyncio.run(run(args))
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()
