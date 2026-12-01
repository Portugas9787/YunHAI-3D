"""Live 4D Gaussian rendering with the existing fdanyone rasterizer."""

from bisect import bisect_right
from dataclasses import dataclass
from itertools import product

import cv2
import numpy as np
import torch
from fdanyone.reconstruction.checkpoint import load_render_model, render_config
from fdanyone.reconstruction.rasterizer import Camera, render
from fdanyone.reconstruction.viewer.camera import world_up


BOX_EDGES = [(a, b) for a in range(8) for b in range(a + 1, 8) if a ^ b in (1, 2, 4)]


@dataclass
class Segment:
    model: object
    settings: dict
    axes: np.ndarray
    foot: np.ndarray
    scale: float
    times: np.ndarray
    low: np.ndarray
    high: np.ndarray


class YunhaiRenderer:
    def __init__(self, model_paths, person_height):
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA is required to render Yunhai")
        if not model_paths:
            raise ValueError("Supply at least one 4DGS checkpoint")
        self.device = "cuda:0"
        self.segments = [self.load_segment(path, person_height) for path in model_paths]
        lengths = [part.times[-1] - part.times[0] for part in self.segments]
        self.starts = np.r_[0, np.cumsum(lengths[:-1])]
        self.duration = float(sum(lengths))
        self.box = np.array(list(product(*zip(
            np.min([part.low for part in self.segments], axis=0),
            np.max([part.high for part in self.segments], axis=0),
        ))))

    @torch.inference_mode()
    def load_segment(self, path, person_height):
        payload, model = load_render_model(path, self.device)
        settings = render_config(payload["config"])
        model.eval().requires_grad_(False)
        up = world_up(payload["cameras"])
        reference = np.linalg.inv(np.asarray(payload["cameras"][0]["w2c"]))
        right = reference[:3, 0] - up * (reference[:3, 0] @ up)
        right /= np.linalg.norm(right)
        axes = np.column_stack((right, up, np.cross(right, up)))
        xyz = model.xyz[model.opacity[:, 0].sigmoid() > .1].cpu().numpy() * settings["space_scale"]
        low, high = np.quantile(xyz @ axes, [.005, .995], axis=0)
        foot = np.array([(low[0] + high[0]) * .5, low[1], (low[2] + high[2]) * .5])
        scale = person_height / (high[1] - low[1])
        times = np.asarray(payload["times"], dtype=np.float64)
        if len(times) < 2 or not np.isfinite(times).all() or (np.diff(times) <= 0).any():
            raise ValueError(f"Invalid Yunhai animation clock: {path}")
        return Segment(model, settings, axes, axes @ foot, scale, times,
                       (low - foot) * scale, (high - foot) * scale)

    def animation_at(self, elapsed):
        offset = float(np.clip(elapsed, 0, self.duration))
        index = bisect_right(self.starts, offset) - 1
        part = self.segments[index]
        stamp = np.clip(part.times[0] + offset - self.starts[index], part.times[0], part.times[-1])
        return index, part, float(stamp)

    @torch.inference_mode()
    def compose(self, bgr, c2w, k, elapsed):
        height, width = bgr.shape[:2]
        index, part, model_time = self.animation_at(elapsed)
        native = np.eye(4)
        native[:3, :3] = part.axes @ c2w[:3, :3]
        native[:3, 3] = part.axes @ (c2w[:3, 3] / part.scale) + part.foot
        camera = Camera(
            dict(K=k.tolist(), w2c=np.linalg.inv(native).tolist(), width=width, height=height),
            self.device, image_scale=1.0, space_scale=part.settings["space_scale"],
            near=part.settings["near"], far=part.settings["far"],
        )
        rgb, alpha, _ = render(
            part.model, camera, model_time, marginal_threshold=part.settings["marginal_threshold"],
        )
        color = rgb.flip(0).permute(1, 2, 0)
        opacity = alpha.permute(1, 2, 0)
        background = torch.from_numpy(bgr).to(self.device)
        composite = (color * 255 + background * (1 - opacity)).clamp_(0, 255).byte().cpu().numpy()
        return composite, index

    def draw_box(self, image, c2w, k):
        height, width = image.shape[:2]
        camera = (self.box - c2w[:3, 3]) @ c2w[:3, :3]
        plane = camera @ k.T
        pixels = plane[:, :2] / np.maximum(plane[:, 2:], .025)
        pixels = np.rint(np.clip(pixels, -100000, 100000)).astype(int)
        for a, b in BOX_EDGES:
            if camera[a, 2] < .025 or camera[b, 2] < .025:
                continue
            visible, first, second = cv2.clipLine((0, 0, width, height), tuple(pixels[a]), tuple(pixels[b]))
            if visible:
                cv2.line(image, first, second, (240, 210, 50), 2, cv2.LINE_AA)

    def warm(self, k):
        # Warm each resident model and the CUDA rasterizer before accepting a browser connection.
        c2w = np.eye(4)
        c2w[:3, :3] = np.diag([1, -1, -1])
        c2w[:3, 3] = [0., .85, 3.]
        frame = np.zeros((180, 320, 3), dtype=np.uint8)
        k = k.copy()
        k[:2] *= .5
        for offset in self.starts:
            self.compose(frame, c2w, k, offset + .01)
