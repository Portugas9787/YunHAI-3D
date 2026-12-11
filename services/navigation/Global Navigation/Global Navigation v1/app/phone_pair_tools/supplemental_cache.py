"""Restore the native search tree for the map's additional SIFT landmarks."""
import hashlib
from pathlib import Path
import platform
import re
import struct
import sys

import cv2

from .sift_cache import _digest, _opencv_path


def _restore(path, descriptors):
    tree = cv2.flann_Index()
    with _opencv_path(path, reading=True) as filename:
        if not tree.load(descriptors, filename):
            raise ValueError("Cannot load the supplemental SIFT trees")
    return tree


def _current(directory, key, descriptors):
    saved_key, digest = (directory / "current").read_text(encoding="ascii").split()
    if saved_key != key or not re.fullmatch(r"[a-f0-9]{64}", digest):
        raise ValueError("Invalid supplemental SIFT cache pointer")
    path = directory / (digest[:20] + ".flann")
    if _digest(path) != digest:
        raise ValueError("Incomplete supplemental SIFT index")
    return _restore(path, descriptors), path


def descriptor_key(descriptors):
    # The tree depends on the ordered descriptor matrix. Geometry and labels remain in the NPZ.
    version = f"supplemental-kdtree4-v1:{sys.byteorder}:{platform.machine()}:{struct.calcsize('P')}:"
    signature = hashlib.sha256((version + cv2.getBuildInformation()).encode())
    signature.update(memoryview(descriptors).cast("B"))
    return signature.hexdigest()


def supplemental_trees(map_dir, descriptors):
    tree, _ = _current(Path(map_dir) / "supplemental", descriptor_key(descriptors), descriptors)
    return tree
