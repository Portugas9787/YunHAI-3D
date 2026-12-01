"""Select stable reference frames and compare new views with the known scene."""

from collections import deque

import cv2
import numpy as np


STABLE_SECONDS = .5


class CameraMotion:
    def __init__(self):
        self.previous = self.points = self.stamp = self.quiet_since = None
        self.waiting_reason = "waiting_stable"

    def observe(self, gray, stamp):
        small = cv2.resize(gray, (320, 180), interpolation=cv2.INTER_AREA)
        quiet = False
        self.waiting_reason = "waiting_stable"
        if self.previous is not None:
            gap = stamp - self.stamp
            if gap <= .4 and self.points is not None and len(self.points) >= 24:
                quiet = self.is_quiet(small, gap)
                if not quiet:
                    self.waiting_reason = "camera_moving"
        self.points = cv2.goodFeaturesToTrack(small, 90, .015, 7)
        if self.points is None or len(self.points) < 24:
            quiet = False
            self.waiting_reason = "waiting_features"
        if quiet:
            if self.quiet_since is None:
                self.quiet_since = self.stamp
        else:
            self.quiet_since = None
        self.previous, self.stamp = small, stamp
        return self.quiet_since is not None and stamp - self.quiet_since >= STABLE_SECONDS

    def is_quiet(self, small, gap):
        moved, forward, error = cv2.calcOpticalFlowPyrLK(self.previous, small, self.points, None, maxLevel=2)
        if moved is None:
            return False
        returned, backward, _ = cv2.calcOpticalFlowPyrLK(small, self.previous, moved, None, maxLevel=2)
        if returned is None:
            return False
        consistent = (forward[:, 0] == 1) & (backward[:, 0] == 1) & (error[:, 0] < 30)
        consistent &= np.linalg.norm(self.points[:, 0] - returned[:, 0], axis=1) < 1.25
        if consistent.sum() < max(14, .45 * len(self.points)):
            return False
        flow = np.linalg.norm(self.points[consistent, 0] - moved[consistent, 0], axis=1)
        median, upper = np.quantile(flow, [.5, .75])
        units = 320 * max(gap, 1 / 30)
        return median <= .036 * units and upper <= .060 * units


class SceneViews:
    """Retain the reference and recent views that localized on the same map."""

    def __init__(self, reference):
        self.detector = cv2.ORB_create(nfeatures=600, fastThreshold=12)
        self.matcher = cv2.BFMatcher(cv2.NORM_HAMMING)
        self.reference = self.describe(reference)
        self.recent = deque(maxlen=16)
        self.last_recorded = -float("inf")

    def describe(self, gray):
        small = cv2.resize(gray, (320, 180), interpolation=cv2.INTER_AREA)
        points, descriptors = self.detector.detectAndCompute(small, None)
        if descriptors is None or len(descriptors) < 24:
            return None
        return np.array([point.pt for point in points], dtype=np.float32), descriptors

    def record(self, gray, stamp):
        if stamp - self.last_recorded >= .8:
            self.last_recorded = stamp
            view = self.describe(gray)
            if view is not None:
                self.recent.append(view)

    def is_different(self, gray):
        current = self.describe(gray)
        known = [*self.recent, self.reference]
        if current is None or not any(view is not None for view in known):
            return False
        points, descriptors = current
        for view in reversed(known):
            if view is None:
                continue
            original_points, original_descriptors = view
            pairs = self.matcher.knnMatch(descriptors, original_descriptors, k=2)
            matches = [pair[0] for pair in pairs if len(pair) == 2 and pair[0].distance < .8 * pair[1].distance]
            if len(matches) < 12:
                continue
            source = points[[match.queryIdx for match in matches]]
            target = original_points[[match.trainIdx for match in matches]]
            _, mask = cv2.findHomography(source, target, cv2.RANSAC, 3., maxIters=400)
            if mask is not None and mask.sum() >= 10:
                support = source[mask[:, 0].astype(bool)]
                if np.linalg.norm(np.ptp(support, axis=0)) >= 32:
                    return False
        return True
