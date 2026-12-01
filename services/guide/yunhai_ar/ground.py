"""Recognize usable ground and desk regions on a stable camera frame."""

from dataclasses import dataclass

import cv2
import numpy as np

from tracker import TRACK_HEIGHT, TRACK_WIDTH


@dataclass(frozen=True)
class GroundView:
    floor: np.ndarray
    table: np.ndarray


class GroundSegmenter:
    def __init__(self, model_dir):
        import torch
        from transformers import SegformerForSemanticSegmentation, SegformerImageProcessor

        self.torch = torch
        self.model = SegformerForSemanticSegmentation.from_pretrained(
            model_dir, local_files_only=True, use_safetensors=True,
        ).eval()
        self.preprocess = SegformerImageProcessor.from_pretrained(model_dir, local_files_only=True)
        labels = {str(label).strip().lower(): int(index) for index, label in self.model.config.id2label.items()}
        self.floor_ids = [labels[name] for name in ("floor", "rug", "carpet") if name in labels]
        self.table_ids = [labels[name] for name in ("table", "desk") if name in labels]
        if not self.floor_ids or not self.table_ids:
            raise ValueError("The scene model must recognize floors and tables")

    def __call__(self, bgr):
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        inputs = self.preprocess(images=rgb, return_tensors="pt")
        with self.torch.inference_mode():
            probabilities = self.model(**inputs).logits[0].softmax(dim=0)
            labels = probabilities.argmax(dim=0).numpy()
            floor = self.mask(labels, probabilities, self.floor_ids)
            table = self.mask(labels, probabilities, self.table_ids)
        floor = cv2.morphologyEx(floor, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))
        count, components, areas, _ = cv2.connectedComponentsWithStats(floor)
        if count < 2:
            return None
        index = 1 + int(areas[1:, cv2.CC_STAT_AREA].argmax())
        main_floor = components == index
        if (main_floor.mean() < .12 or main_floor[TRACK_HEIGHT // 2:].mean() < .15
                or areas[index, cv2.CC_STAT_WIDTH] < TRACK_WIDTH * .25):
            return None
        return GroundView(main_floor, table.astype(bool))

    @staticmethod
    def mask(labels, probabilities, category_ids):
        confident = np.isin(labels, category_ids) & (probabilities[category_ids].sum(dim=0).numpy() >= .40)
        return cv2.resize(confident.astype(np.uint8), (TRACK_WIDTH, TRACK_HEIGHT), interpolation=cv2.INTER_NEAREST)
