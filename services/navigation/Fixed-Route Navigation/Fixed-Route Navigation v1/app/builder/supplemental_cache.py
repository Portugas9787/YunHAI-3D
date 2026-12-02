"""Build native supplemental SIFT search trees before exporting a map."""
import os
from pathlib import Path
import tempfile

import cv2
import numpy as np

from phone_pair_tools.sift_cache import _digest, _opencv_path
from phone_pair_tools.supplemental_cache import _current, _restore, descriptor_key
from .sift_cache import _writer


def _trees(map_dir, descriptors):
    key = descriptor_key(descriptors)
    directory = Path(map_dir) / "localization_cache" / "supplemental" / key[:20]
    recoverable = (OSError, UnicodeError, ValueError, cv2.error)
    try:
        return _current(directory, key, descriptors)
    except recoverable:
        pass
    with _writer(directory):
        try:
            return _current(directory, key, descriptors)
        except recoverable:
            pass
        cv2.setRNGSeed(81)
        fresh = cv2.flann_Index(descriptors, dict(algorithm=1, trees=4))
        with tempfile.TemporaryDirectory(prefix="build-", dir=directory) as tmp:
            stage = Path(tmp) / "tree.flann"
            with _opencv_path(stage, reading=False) as filename:
                fresh.save(filename)
            restored = _restore(stage, descriptors)
            samples = descriptors[np.linspace(0, len(descriptors)-1, min(len(descriptors), 32), dtype=int)]
            settings = dict(checks=64)
            original = fresh.knnSearch(samples, 8, params=settings)
            loaded = restored.knnSearch(samples, 8, params=settings)
            if any(not np.array_equal(a,b) for a,b in zip(original,loaded)):
                raise ValueError("Restored supplemental SIFT neighbours differ")
            digest = _digest(stage)
            target = directory / (digest[:20] + ".flann")
            os.replace(stage, target)
            pointer = Path(tmp) / "current"
            pointer.write_text(key + " " + digest, encoding="ascii")
            os.replace(pointer, directory / "current")
        return restored, target


def prepare_supplemental_cache(map_dir, bank_path):
    """Build native lookup trees for the published supplementary landmarks, if installed."""
    map_dir = Path(map_dir)
    with np.load(bank_path, allow_pickle=False) as source:
        if str(source["frozen_sha256"].item()) != _digest(map_dir / "frozen.json"):
            raise ValueError("补充定位索引与所选地图的指纹不一致")
        desc = np.ascontiguousarray(source["desc"], dtype=np.float32)
        if desc.ndim != 2 or desc.shape[1] != 128 or len(desc) < 18:
            raise ValueError("补充定位索引描述子无效")
    return _trees(map_dir, desc)[1]
