"""Build and atomically publish native SIFT search data from COLMAP reconstruction output."""
from contextlib import contextmanager
import errno
import json
import os
from pathlib import Path
import re
import tempfile
import time
import uuid

import cv2
import numpy as np

from phone_pair_tools.sift_cache import _digest, _open_assets, _opencv_path, cache_key


def _identity(map_dir, sparse):
    # A ZIP extractor can round or replace mtimes. Restore the published identity only
    # for an input whose new timestamp is backed by the original file's exact bytes.
    try:
        portable = json.loads((map_dir / "localization_cache/portable-sources.json").read_bytes())
    except (OSError, ValueError):
        portable = {}
    if not isinstance(portable, dict):
        portable = {}
    sources = {}
    for path in _source_paths(map_dir, sparse):
        stat = path.stat()
        timestamp = stat.st_mtime_ns
        saved = portable.get(path.name)
        if (isinstance(saved, list) and len(saved) == 3
                and type(saved[0]) is int and saved[0] == stat.st_size
                and type(saved[1]) is int and saved[1] != timestamp
                and isinstance(saved[2], str) and re.fullmatch(r"[a-f0-9]{64}", saved[2])
                and _digest(path) == saved[2]):
            timestamp = saved[1]
        sources[path.name] = [stat.st_size, timestamp]
    return cache_key(sources, _digest(map_dir / "frozen.json"))


def _source_paths(map_dir, sparse):
    paths = [map_dir/"database.db"]
    for component in ("cameras", "images", "points3D", "frames", "rigs"):
        paths.extend(p for ext in (".bin", ".txt") if (p := sparse/(component+ext)).is_file())
    wal = map_dir/"database.db-wal"
    try:
        if wal.stat().st_size > 32:
            paths.append(wal)
    except FileNotFoundError:
        pass
    return paths


def portable_source_manifest(map_dir, sparse=None):
    """Return size, original timestamp and content hash of each input to a published index."""
    map_dir = Path(map_dir)
    sparse = Path(sparse) if sparse is not None else map_dir / "sparse/0"
    entries = {}
    for path in _source_paths(map_dir, sparse):
        stat = path.stat()
        digest = _digest(path)
        after = path.stat()
        if (after.st_size, after.st_mtime_ns) != (stat.st_size, stat.st_mtime_ns):
            raise RuntimeError(f"Map input changed while packaging: {path}")
        entries[path.name] = [stat.st_size, stat.st_mtime_ns, digest]
    return entries


@contextmanager
def _writer(directory):
    directory.mkdir(parents=True, exist_ok=True)
    with (directory/"writer.lock").open("a+b") as f:
        if os.name == "nt":
            import msvcrt
            if not f.tell():
                f.write(b"0")
                f.flush()
            f.seek(0)
            while True:
                try:
                    msvcrt.locking(f.fileno(), msvcrt.LK_NBLCK, 1)
                    break
                except OSError as err:
                    if err.errno not in (errno.EACCES, errno.EDEADLK, errno.EAGAIN):
                        raise
                    time.sleep(.2)
        else:
            import fcntl
            fcntl.flock(f, fcntl.LOCK_EX)
        # Closing the handle releases the lock on both platforms, including after failures.
        yield


def _write_assets(stage, key, xyz, features, index, refs):
    np.save(stage/"world.npy", xyz)
    np.save(stage/"global.npy", features)
    offsets = np.cumsum([0, *(len(ids) for _, ids, _ in refs)], dtype=np.int64)
    np.save(stage/"offsets.npy", offsets)
    total = int(offsets[-1])
    ids_file = np.lib.format.open_memmap(stage/"ids.npy", mode="w+", dtype="int32", shape=(total,))
    desc_file = np.lib.format.open_memmap(stage/"views.npy", mode="w+", dtype="uint8", shape=(total,128))
    for i, (_, ids, desc) in enumerate(refs):
        sl = slice(offsets[i], offsets[i+1])
        ids_file[sl], desc_file[sl] = ids, desc
    ids_file.flush()
    desc_file.flush()
    del ids_file, desc_file
    with _opencv_path(stage/"trees.flann", reading=False) as filename:
        index.save(filename)
    # Store exact answers, so a native format incompatibility cannot silently affect navigation.
    sample = np.linspace(0, len(features)-1, min(24,len(features)), dtype=int)
    neighbours, distances = index.knnSearch(np.ascontiguousarray(features[sample]),2,params={"checks":40})
    assets = {}
    for path in stage.iterdir():
        stat = path.stat()
        assets[path.name] = [stat.st_size, stat.st_mtime_ns, _digest(path)]
    meta = dict(key=key, files=assets, names=[name for name,_,_ in refs],
                sample=sample.tolist(), neighbours=neighbours.tolist(), distances=distances.tolist())
    (stage/"index.json").write_text(json.dumps(meta, ensure_ascii=False),encoding="utf-8")


def _active(directory, key, load):
    generation = (directory/"current").read_text(encoding="ascii").strip()
    if not re.fullmatch(r"[a-f0-9]{32}",generation):
        raise ValueError("Invalid SIFT cache generation")
    stage = directory/generation
    data = _open_assets(stage,key)
    return data if load else stage


def _ensure(map_dir, sparse, load):
    map_dir = Path(map_dir).resolve()
    sparse = Path(sparse).resolve() if sparse is not None else map_dir/"sparse/0"
    key = _identity(map_dir,sparse)
    # Keep nested Windows project paths below MAX_PATH. The complete identity
    # remains in index.json and _active validates it before returning any data.
    directory = map_dir/"localization_cache/sift"/key[:20]
    recoverable = (OSError, ValueError, KeyError, IndexError, TypeError, cv2.error)
    try:
        return _active(directory,key,load)
    except recoverable:
        pass
    with _writer(directory):
        try:
            return _active(directory,key,load)
        except recoverable:
            pass
        from .sift_features import load_map
        with tempfile.TemporaryDirectory(prefix="build-",dir=directory) as tmp:
            stage=Path(tmp)
            cv2.setRNGSeed(81)
            model,xyz,features,index,refs=load_map(map_dir,sparse,compact_refs=True)
            del model
            _write_assets(stage,key,xyz,features,index,refs)
            del xyz,features,index,refs
            _open_assets(stage,key)  # Validate before any reader can select this generation.
            if _identity(map_dir,sparse)!=key:
                raise RuntimeError("Map data changed while building the SIFT index")
            generation=uuid.uuid4().hex
            final=directory/generation
            stage.rename(final)
        pointer=directory/("current-"+generation)
        pointer.write_text(generation,encoding="ascii")
        os.replace(pointer,directory/"current")
        return _open_assets(final,key) if load else final


def prepare_sift_cache(map_dir, sparse=None):
    """Prepare the persistent map index during map publication or retrofit a frozen map."""
    return _ensure(map_dir,sparse,load=False)
