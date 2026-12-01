"""Online ORB-SLAM3 tracking and reference-image floor placement."""

from dataclasses import dataclass
import struct
import subprocess
import tempfile
from pathlib import Path

import cv2
import numpy as np

TRACK_WIDTH, TRACK_HEIGHT = 640, 360
TRACKING_OK = 2
TRACK_REPLY = struct.Struct("<iQi64s")
MAP_REPLY = struct.Struct("<id64s")


def camera_matrix(focal_factor):
    focal = TRACK_WIDTH * focal_factor
    return np.array([[focal, 0, TRACK_WIDTH / 2], [0, focal, TRACK_HEIGHT / 2], [0, 0, 1]], dtype=np.float64)


class OrbTracker:
    def __init__(self, host, vocabulary, intrinsic):
        with tempfile.TemporaryDirectory(prefix="yunhai-orb-") as temporary:
            config = Path(temporary) / "camera.yaml"
            config.write_text(f"""%YAML:1.0
File.version: "1.0"
Camera.type: "PinHole"
Camera1.fx: {intrinsic[0, 0]:.6f}
Camera1.fy: {intrinsic[1, 1]:.6f}
Camera1.cx: {intrinsic[0, 2]:.6f}
Camera1.cy: {intrinsic[1, 2]:.6f}
Camera1.k1: 0.0
Camera1.k2: 0.0
Camera1.p1: 0.0
Camera1.p2: 0.0
Camera.width: {TRACK_WIDTH}
Camera.height: {TRACK_HEIGHT}
Camera.fps: 30
Camera.RGB: 0
ORBextractor.nFeatures: 1200
ORBextractor.scaleFactor: 1.2
ORBextractor.nLevels: 8
ORBextractor.iniThFAST: 20
ORBextractor.minThFAST: 7
Viewer.KeyFrameSize: 0.05
Viewer.KeyFrameLineWidth: 1.0
Viewer.GraphLineWidth: 0.9
Viewer.PointSize: 2.0
Viewer.CameraSize: 0.08
Viewer.CameraLineWidth: 3.0
Viewer.ViewpointX: 0.0
Viewer.ViewpointY: -0.7
Viewer.ViewpointZ: -1.8
Viewer.ViewpointF: 500.0
""")
            self.process = subprocess.Popen(
                [str(host.resolve()), str(vocabulary.resolve()), str(config)],
                stdin=subprocess.PIPE, stdout=subprocess.PIPE,
            )
            try:
                if self.receive(1) != b"Y":
                    raise RuntimeError("ORB-SLAM3 failed to initialize")
            except BaseException:
                self.close()
                raise

    def send(self, command, *parts):
        self.process.stdin.write(command)
        for part in parts:
            self.process.stdin.write(part)
        self.process.stdin.flush()

    def receive(self, count):
        data = self.process.stdout.read(count)
        if len(data) != count:
            raise RuntimeError("ORB-SLAM3 process closed its data pipe")
        return data

    @staticmethod
    def pose(data):
        return np.frombuffer(data, dtype="<f4").reshape(4, 4).astype(np.float64)

    def track(self, gray, stamp):
        self.send(b"T", struct.pack("<d", stamp), memoryview(gray).cast("B"))
        state, map_id, inliers, packed_pose = TRACK_REPLY.unpack(self.receive(TRACK_REPLY.size))
        if state == -2:
            raise RuntimeError("ORB-SLAM3 tracking failed")
        pose = self.pose(packed_pose)
        if state != TRACKING_OK or inliers < 12 or not np.isfinite(pose).all():
            return None, None, inliers
        return pose, map_id, inliers

    def landmarks(self):
        self.send(b"M")
        count, timestamp, foundation = MAP_REPLY.unpack(self.receive(MAP_REPLY.size))
        if not 0 <= count <= 12000:
            raise RuntimeError("ORB-SLAM3 returned an invalid landmark count")
        points = np.frombuffer(self.receive(count * 12), dtype="<f4").reshape(count, 3)
        descriptors = np.frombuffer(self.receive(count * 32), dtype=np.uint8).reshape(count, 32)
        return points, descriptors, self.pose(foundation), timestamp

    def reset(self):
        self.send(b"R")
        if self.receive(1) != b"Y":
            raise RuntimeError("ORB-SLAM3 failed to reset")

    def close(self):
        try:
            if self.process.poll() is None:
                self.send(b"X")
                self.process.wait(timeout=2)
        except (OSError, subprocess.TimeoutExpired):
            self.process.kill()
            self.process.wait()
        finally:
            self.process.stdin.close()
            self.process.stdout.close()


def first_image_pose(gray, points, descriptors, intrinsic):
    detector = cv2.ORB_create(nfeatures=2000, fastThreshold=10)
    keypoints, query = detector.detectAndCompute(gray, None)
    if query is None or len(descriptors) < 2:
        return None
    nearest = cv2.BFMatcher(cv2.NORM_HAMMING).knnMatch(query, descriptors, k=2)
    by_landmark = {}
    for neighbors in nearest:
        if len(neighbors) != 2:
            continue
        first, second = neighbors
        if first.distance < 0.78 * second.distance:
            previous = by_landmark.get(first.trainIdx)
            if previous is None or first.distance < previous.distance:
                by_landmark[first.trainIdx] = first
    if len(by_landmark) < 16:
        return None
    matches = list(by_landmark.values())
    objects = points[[match.trainIdx for match in matches]]
    pixels = np.array([keypoints[match.queryIdx].pt for match in matches], dtype=np.float32)
    return pose_from_image_points(objects, pixels, intrinsic)


def pose_from_image_points(objects, pixels, intrinsic):
    ok, rotation, position, inliers = cv2.solvePnPRansac(
        objects, pixels, intrinsic, None, iterationsCount=120, reprojectionError=3.0,
    )
    if not ok or inliers is None or len(inliers) < 14:
        return None
    w2c = np.eye(4)
    w2c[:3, :3] = cv2.Rodrigues(rotation)[0]
    w2c[:3, 3] = position[:, 0]
    return np.linalg.inv(w2c)


def pose_from_nearby_keyframe(first, reference, points, c2w, intrinsic):
    """Track projected 3D landmarks from the first map keyframe to the anchor image."""
    camera = (points - c2w[:3, 3]) @ c2w[:3, :3]
    front = camera[:, 2] > 1e-6
    points, camera = points[front], camera[front]
    pixels = (camera @ intrinsic.T)[:, :2] / camera[:, 2:]
    visible = ((pixels > 12) & (pixels < [TRACK_WIDTH - 12, TRACK_HEIGHT - 12])).all(axis=1)
    objects = points[visible]
    if len(objects) < 16:
        return None
    source = np.ascontiguousarray(pixels[visible], dtype=np.float32).reshape(-1, 1, 2)
    tracked, forward, _ = cv2.calcOpticalFlowPyrLK(reference, first, source, None, maxLevel=2)
    if tracked is None:
        return None
    returned, backward, _ = cv2.calcOpticalFlowPyrLK(first, reference, tracked, None, maxLevel=2)
    if returned is None:
        return None
    consistent = (forward[:, 0] == 1) & (backward[:, 0] == 1)
    consistent &= np.linalg.norm(source[:, 0] - returned[:, 0], axis=1) < 1.4
    if consistent.sum() < 16:
        return None
    recovered = pose_from_image_points(objects[consistent], tracked[consistent, 0], intrinsic)
    if recovered is not None:
        return recovered
    # A nearly identical adjacent image can use the keyframe's geometric reference.
    if np.median(np.linalg.norm(source[consistent, 0] - tracked[consistent, 0], axis=1)) <= 2.:
        return c2w
    return None


@dataclass(frozen=True)
class FloorAnchor:
    position: np.ndarray
    axes: np.ndarray
    meters_per_unit: float
    method: str = "map_plane"
    scale_source: str = "camera_height"

    def camera_pose(self, c2w):
        result = np.eye(4)
        result[:3, :3] = self.axes.T @ c2w[:3, :3]
        result[:3, 3] = self.axes.T @ (c2w[:3, 3] - self.position) * self.meters_per_unit
        return result


def project_landmarks(points, c2w, intrinsic):
    rotation, center = c2w[:3, :3], c2w[:3, 3]
    camera = (points - center) @ rotation
    visible = camera[:, 2] > 0
    camera, points = camera[visible], points[visible].astype(np.float64)
    pixels = (camera @ intrinsic.T)[:, :2] / camera[:, 2:]
    visible = ((pixels >= 0) & (pixels < [TRACK_WIDTH, TRACK_HEIGHT])).all(axis=1)
    return points[visible], pixels[visible]


def points_in_mask(pixels, mask):
    x, y = pixels.astype(int).T
    return mask[y, x]


def tabletop_scale(points, pixels, table_mask, floor_point, up, camera_height_units):
    selected = points_in_mask(pixels, table_mask)
    points, pixels = points[selected], pixels[selected]
    heights = (points - floor_point) @ up
    above = (heights > camera_height_units * .26) & (heights < camera_height_units * 1.7)
    heights, points, pixels = heights[above], points[above], pixels[above]
    if len(heights) < 9:
        return None
    tolerance = camera_height_units * .05
    ordered = np.sort(heights)
    counts = np.searchsorted(ordered, heights + tolerance) - np.searchsorted(ordered, heights - tolerance)
    supported = np.abs(heights - heights[np.argmax(counts)]) <= tolerance
    if supported.sum() < max(9, len(heights) * .28):
        return None
    span = np.ptp(np.quantile(pixels[supported], [.1, .9], axis=0), axis=0)
    if np.any(span < [TRACK_WIDTH * .055, TRACK_HEIGHT * .018]):
        return None
    surface = points[supported]
    _, extent, vectors = np.linalg.svd(surface - surface.mean(axis=0), full_matrices=False)
    if extent[1] < camera_height_units * .05 or abs(vectors[-1] @ up) < .94:
        return None
    scale = .75 / float(np.median(heights[supported]))
    return scale if .44 <= camera_height_units * scale <= 2.85 else None


def place_on_floor(projected, c2w, intrinsic, ground, floor_samples, origin, up, camera_height, method,
                   *, reliable_normal):
    rotation, center = c2w[:3, :3], c2w[:3, 3]
    height = float(up @ (center - origin))
    if height <= 0:
        return None
    low, high = np.quantile(floor_samples, [.10, .90], axis=0)
    y, x = np.nonzero(ground.floor)
    candidates = np.column_stack((x, y))
    supported = np.all((candidates >= low) & (candidates <= high), axis=1)
    candidates = candidates[supported]
    if not len(candidates):
        return None
    clearance = cv2.distanceTransform(ground.floor.astype(np.uint8), cv2.DIST_L2, 3)
    x, y = candidates.T
    target = np.clip([TRACK_WIDTH * .50, TRACK_HEIGHT * .82], low, high)
    distance = np.linalg.norm((candidates - target) / [TRACK_WIDTH, TRACK_HEIGHT], axis=1)
    score = distance - .6 * np.minimum(clearance[y, x], 34) / TRACK_HEIGHT
    pixel = candidates[np.argmin(score)]
    ray = rotation @ np.linalg.solve(intrinsic, [*pixel, 1.])
    denominator = float(up @ ray)
    if denominator > -.09:
        return None
    position = center - ray * height / denominator
    front = center - position
    front -= up * (front @ up)
    length = np.linalg.norm(front)
    if length < 1e-7:
        return None
    front /= length
    axes = np.column_stack((np.cross(up, front), up, front))
    table_scale = tabletop_scale(*projected, ground.table, origin, up, height) if reliable_normal else None
    if table_scale is not None:
        return FloorAnchor(position, axes, table_scale, method, "table_75cm")
    return FloorAnchor(position, axes, camera_height / height, method)


def estimate_floor(points, c2w, intrinsic, camera_height, ground, *, camera_up=None):
    rotation, center = c2w[:3, :3], c2w[:3, 3]
    projected = project_landmarks(points, c2w, intrinsic)
    points, pixels = projected
    selected = points_in_mask(pixels, ground.floor) & (pixels[:, 1] > TRACK_HEIGHT * .48)
    points, pixels = points[selected], pixels[selected]
    if len(points) < 20:
        return None

    # A semantic floor mask excludes horizontal furniture before fitting the plane.
    image_up = -rotation[:, 1] if camera_up is None else rotation @ camera_up
    extent = np.linalg.norm(np.quantile(points, .9, axis=0) - np.quantile(points, .1, axis=0))
    if extent < 1e-6:
        return None
    random = np.random.default_rng(42)
    samples = points[random.integers(0, len(points), (600, 3))]
    normals = np.cross(samples[:, 1] - samples[:, 0], samples[:, 2] - samples[:, 0])
    lengths = np.linalg.norm(normals, axis=1)
    normals /= np.maximum(lengths[:, None], 1e-12)
    normals *= np.sign(normals @ image_up)[:, None]
    height_at_camera = np.einsum("ij,ij->i", normals, center - samples[:, 0])
    # A hand-held camera may pitch down, while the projected floor should keep
    # Yunhai upright in the reference view. Discard strongly rolled planes.
    plausible = (lengths > 1e-10) & (normals @ image_up > .79)
    plausible &= (np.abs(normals @ rotation[:, 0]) < .25) & (height_at_camera > extent * .08)
    normals, origins = normals[plausible], samples[plausible, 0]
    if not len(normals):
        return None
    # The visible ground should have support spread across the lower view.
    weights = .6 + pixels[:, 1] / TRACK_HEIGHT
    distances = np.abs(points @ normals.T - np.einsum("ij,ij->i", normals, origins))
    masks = distances < extent * .016
    scores = np.einsum("ij,i->j", masks, weights)
    supported = masks[:, int(np.argmax(scores))]
    if supported.sum() < max(16, len(points) * .17):
        return None
    support = points[supported]
    spread = np.ptp(np.quantile(pixels[supported], [.10, .90], axis=0), axis=0)
    if spread[0] < TRACK_WIDTH * .10 or spread[1] < TRACK_HEIGHT * .035:
        return None
    origin = support.mean(axis=0)
    up = np.linalg.svd(support - origin, full_matrices=False)[2][-1]
    up *= np.sign(up @ (center - origin))
    if up @ image_up < .79 or abs(up @ rotation[:, 0]) > .25:
        return None
    height = float(up @ (center - origin))
    if height < extent * .08:
        return None

    return place_on_floor(projected, c2w, intrinsic, ground, pixels[supported], origin, up, camera_height,
                          "map_plane", reliable_normal=True)


def estimate_camera_up(gray, intrinsic):
    """Estimate world up in camera coordinates from converging vertical lines."""
    found = cv2.createLineSegmentDetector().detect(gray)[0]
    if found is None:
        return None
    lines = found.reshape(-1, 2, 2)
    dx, dy = np.abs(lines[:, 1] - lines[:, 0]).T
    lines = lines[(dy > 25) & (dx < dy * .32)]
    if len(lines) < 6:
        return None
    lengths = np.linalg.norm(lines[:, 1] - lines[:, 0], axis=1)
    longest = np.argsort(lengths)[-64:]
    lines, lengths = lines[longest], lengths[longest]
    midpoint_x = lines[:, :, 0].mean(axis=1)
    pixels = np.concatenate((lines, np.ones((*lines.shape[:2], 1))), axis=2)
    rays = pixels @ np.linalg.inv(intrinsic).T
    normals = np.cross(rays[:, 0], rays[:, 1])
    normals /= np.linalg.norm(normals, axis=1, keepdims=True)

    left, right = np.triu_indices(len(lines), 1)
    spread = np.abs(midpoint_x[left] - midpoint_x[right]) > TRACK_WIDTH * .06
    candidates = np.cross(normals[left[spread]], normals[right[spread]])
    candidates /= np.maximum(np.linalg.norm(candidates, axis=1, keepdims=True), 1e-9)
    candidates *= np.sign(-candidates[:, 1:2])
    candidates = candidates[(candidates[:, 1] < -.86) & (np.abs(candidates[:, 0]) < .14)]
    if not len(candidates):
        return None

    residuals = np.abs(normals @ candidates.T)
    tolerance = .004
    scores = lengths @ np.maximum(0, 1 - (residuals / tolerance) ** 2)
    support = residuals[:, np.argmax(scores)] < tolerance
    if support.sum() < 6 or lengths[support].sum() < .35 * lengths.sum():
        return None
    if np.ptp(midpoint_x[support]) < TRACK_WIDTH * .25:
        return None
    up = np.linalg.svd(normals[support] * np.sqrt(lengths[support, None]), full_matrices=False)[2][-1]
    up *= np.sign(-up[1])
    if up[1] < -.86 and abs(up[0]) < .14:
        return up
    return None


def estimate_first_view_anchor(points, c2w, intrinsic, camera_height, ground, *, camera_up=None):
    """Use a consistent patch of mapped floor when its global plane is underconstrained."""
    projected = project_landmarks(points, c2w, intrinsic)
    points, pixels = projected
    selected = points_in_mask(pixels, ground.floor)
    points, pixels = points[selected], pixels[selected]
    if len(pixels) < 14:
        return None
    target = np.array([TRACK_WIDTH * .46, TRACK_HEIGHT * .85])
    distance = np.linalg.norm((pixels - target) / [TRACK_WIDTH * .16, TRACK_HEIGHT * .14], axis=1)
    nearby = np.flatnonzero((distance <= 1.9) & (pixels[:, 1] > TRACK_HEIGHT * .59))
    if len(nearby) < 12:
        return None
    closest = nearby[np.argsort(distance[nearby])[:24]]
    rotation, center = c2w[:3, :3], c2w[:3, 3]
    up = -rotation[:, 1] if camera_up is None else rotation @ camera_up
    heights = (center - points[closest]) @ up
    height = float(np.median(heights))
    if height <= 0 or np.median(np.abs(heights - height)) > height * .10:
        return None
    consistent = np.abs(heights - height) <= height * .15
    if consistent.sum() < 10:
        return None
    origin = center - up * height
    method = "first_view_depth" if camera_up is None else "first_view_verticals"
    return place_on_floor(projected, c2w, intrinsic, ground, pixels[closest][consistent], origin, up, camera_height,
                          method, reliable_normal=camera_up is not None)
