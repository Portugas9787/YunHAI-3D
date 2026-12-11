"""Read prebuilt numeric localization data without copying an entire reference map."""
from pathlib import Path
import json
import math
import os
import struct
import zipfile

import numpy as np


def read_model_camera(model_dir):
    """Read the legacy single-camera calibration; never choose among several lenses."""
    import pycolmap as p
    model_dir = Path(model_dir)
    path = model_dir / "cameras.bin"
    if path.is_file():
        with path.open("rb") as source:
            count, = struct.unpack("<Q", source.read(8))
            if count != 1:
                raise ValueError("Multi-camera maps require an explicit query camera calibration")
            if count == 1:
                camera_id, model, width, height = struct.unpack("<IiQQ", source.read(24))
                params = np.frombuffer(source.read(), dtype="<f8").copy()
                camera = p.Camera(camera_id=camera_id, model=p.CameraModelId(model),
                                  width=width, height=height, params=params)
                if not camera.verify_params():
                    raise ValueError(f"Invalid camera parameters in {path}")
                return camera
    cameras = p.Reconstruction(model_dir).cameras
    if len(cameras) != 1:
        raise ValueError("Multi-camera maps require an explicit query camera calibration")
    return next(iter(cameras.values()))


def resolve_query_camera(model_dir, calibration_path=None, *, map_dir=None):
    """Resolve an independent query prior into the 960x540 tracking canvas.

    Only legacy single-camera maps may omit the prior. A reference camera is
    never selected by image similarity, filename, or the query recording.
    """
    import pycolmap as p
    model_dir = Path(model_dir)
    default = (Path(map_dir) if map_dir is not None else model_dir.parent.parent) / "query_camera.json"
    path = Path(calibration_path) if calibration_path is not None else default
    if calibration_path is None and not path.exists():
        return read_model_camera(model_dir)
    record = json.loads(path.read_text(encoding="utf-8-sig"))
    if not isinstance(record, dict) or record.get("model") not in ("SIMPLE_PINHOLE", "PINHOLE"):
        raise ValueError("Query calibration must describe a supported pinhole camera")
    width, height = record.get("width"), record.get("height")
    if (type(width) is not int or type(height) is not int or width <= 0 or height <= 0
            or width * 540 != height * 960):
        raise ValueError("Query calibration aspect ratio must match the 960x540 tracking canvas")
    params = np.asarray(record.get("params"), dtype=np.float64)
    camera = p.Camera(camera_id=1, model=record["model"], width=width, height=height, params=params)
    if (not camera.verify_params() or not np.isfinite(params).all()
            or np.any(params[list(camera.focal_length_idxs())] <= 0)):
        raise ValueError("Invalid query camera parameters")
    camera.rescale(960, 540)
    return camera


def read_bank_arrays(path, names=None):
    """Map stored NPY members in place; read compressed NPZ files normally."""
    arrays = {}
    with open(path, "rb") as raw, zipfile.ZipFile(raw) as archive:
        if names is None:
            names = [info.filename[:-4] for info in archive.infolist() if info.filename.endswith(".npy")]
        for name in names:
            info = archive.getinfo(name + ".npy")
            if info.compress_type != zipfile.ZIP_STORED:
                with archive.open(info) as member:
                    arrays[name] = np.load(member, allow_pickle=False)
                continue
            # ZIP local headers carry their own name and extra lengths (including ZIP64).
            raw.seek(info.header_offset)
            header = raw.read(30)
            if len(header) != 30 or header[:4] != b"PK\x03\x04" or info.flag_bits & 1:
                raise ValueError(f"Invalid ZIP header for {info.filename}")
            name_size, extra_size = struct.unpack_from("<HH", header, 26)
            raw.seek(name_size + extra_size, os.SEEK_CUR)
            start = raw.tell()
            version = np.lib.format.read_magic(raw)
            if version not in ((1, 0), (2, 0)):
                with archive.open(info) as member:
                    arrays[name] = np.load(member, allow_pickle=False)
                continue
            parse = (np.lib.format.read_array_header_1_0 if version == (1, 0)
                     else np.lib.format.read_array_header_2_0)
            shape, fortran, dtype = parse(raw)
            offset = raw.tell()
            size = math.prod(shape) * dtype.itemsize
            if dtype.hasobject or size != start + info.file_size - offset:
                raise ValueError(f"Invalid numeric array in {info.filename}")
            if size:
                arrays[name] = np.memmap(raw, mode="r", dtype=dtype, offset=offset,
                                         shape=shape, order="F" if fortran else "C")
            else:
                arrays[name] = np.empty(shape, dtype=dtype)
    return arrays
