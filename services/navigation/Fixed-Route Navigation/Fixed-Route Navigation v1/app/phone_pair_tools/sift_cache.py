"""Open the read-only, precomputed SIFT map used by navigation."""
from contextlib import contextmanager
import hashlib
import json
import os
from pathlib import Path
import platform
import shutil
import struct
import sys
import tempfile

import cv2
import numpy as np


def cache_key(source_stats, manifest_digest):
    identity = [1, cv2.__version__, sys.byteorder, platform.machine(), struct.calcsize("P"),
                source_stats, manifest_digest]
    return hashlib.sha256(json.dumps(identity, sort_keys=True).encode()).hexdigest()


def _digest(path):
    with path.open("rb") as src:
        return hashlib.file_digest(src, "sha256").hexdigest()


@contextmanager
def _opencv_path(path, *, reading):
    # The Windows OpenCV binding passes UTF-8 bytes to the ANSI C fopen().
    if os.name != "nt" or str(path).isascii():
        yield str(path)
        return
    try:
        relative = os.path.relpath(path)
    except ValueError:  # different Windows drives
        relative = None
    if relative is not None and relative.isascii():
        yield relative
        return
    # Native code only sees an ASCII name. Python performs the Unicode-aware copy.
    system_temp = Path(tempfile.gettempdir())
    base = system_temp if str(system_temp).isascii() else Path.cwd()
    with tempfile.TemporaryDirectory(prefix="nav-flann-", dir=base) as d:
        alias = Path(d)/"index.bin"
        if reading:
            try:
                os.link(path, alias)
            except OSError:
                shutil.copyfile(path, alias)
        yield str(alias) if str(alias).isascii() else os.path.relpath(alias)
        if not reading:
            shutil.copyfile(alias, path)


def _open_assets(stage, key):
    meta = json.loads((stage/"index.json").read_bytes())
    if meta["key"] != key:
        raise ValueError("SIFT cache belongs to a different map")
    for name in ("trees.flann","global.npy","world.npy","ids.npy","views.npy","offsets.npy"):
        size,mtime,sha = meta["files"][name]
        path = stage/name
        stat = path.stat()
        if stat.st_size!=size or ((name=="trees.flann" or stat.st_mtime_ns!=mtime) and _digest(path)!=sha):
            raise ValueError(f"Invalid cached SIFT asset: {name}")
    xyz,features,ids,views,offsets = [np.load(stage/name, mmap_mode="r", allow_pickle=False) for name in
                                     ("world.npy","global.npy","ids.npy","views.npy","offsets.npy")]
    names = meta["names"]
    if (xyz.shape!=(len(features),3) or features.shape!=(len(xyz),128) or features.dtype!=np.float32
            or xyz.dtype!=np.float64 or ids.ndim!=1 or ids.dtype!=np.int32 or views.dtype!=np.uint8
            or views.shape!=(len(ids),128) or offsets.shape!=(len(names)+1,) or offsets[0]!=0
            or offsets[-1]!=len(views) or np.any(np.diff(offsets)<=2)):
        raise ValueError("Invalid SIFT feature dimensions or offsets")
    index = cv2.flann_Index()
    with _opencv_path(stage/"trees.flann", reading=True) as filename:
        if not index.load(features,filename):
            raise ValueError("Could not restore native FLANN trees")
    query = np.ascontiguousarray(features[meta["sample"]])
    neighbours,distances = index.knnSearch(query,2,params={"checks":40})
    if not np.array_equal(neighbours,meta["neighbours"]) or not np.array_equal(distances,meta["distances"]):
        raise ValueError("The restored FLANN tree returned different neighbours")
    refs = [(name,ids[a:b],views[a:b]) for name,a,b in zip(names,offsets,offsets[1:])]
    return xyz,features,index,refs


def load_sift_cache(map_dir):
    """Restore exactly the descriptors and native search index bound to this frozen map."""
    map_dir = Path(map_dir)
    directory = map_dir / "sift"
    sources = json.loads((directory / "sources.json").read_bytes())
    source_stats = {name: data[:2] for name, data in sources.items()}
    key = cache_key(source_stats, _digest(map_dir / "frozen.json"))
    return _open_assets(directory, key)
