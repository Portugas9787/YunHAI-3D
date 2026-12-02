"""Find navigation inputs and the active published map."""
import argparse
from dataclasses import dataclass
import json
from pathlib import Path
import re


ROOT = Path(__file__).resolve().parents[2]
MAPS = ROOT / "map"
VIDEOS = ROOT / "videos"


def resolve_video(value):
    path = Path(value).expanduser()
    numbered = re.fullmatch(r"(?:video\s*)?(\d+)(?:\.mp4)?", path.name, re.IGNORECASE)
    candidates = [path.name]
    if numbered:
        number = numbered.group(1)
        candidates.extend((f"video{number}.mp4", f"Video {number}.mp4"))
    elif not path.suffix:
        candidates.append(path.name + ".mp4")
    folders = [path.parent]
    if path == Path(path.name):
        folders.extend((VIDEOS, ROOT))
    for folder in folders:
        for name in dict.fromkeys(candidates):
            candidate = folder / name
            if candidate.is_file():
                return candidate.resolve()
    raise argparse.ArgumentTypeError(f"找不到视频 {value}。请检查编号、文件名或完整路径。")


@dataclass(frozen=True)
class MapFiles:
    directory: Path
    model: Path
    bank: Path
    mode: str
    extra_args: tuple
    background: Path
    coordinates: Path
    reference: str


def read_map(directory=None):
    folder = MAPS if directory is None else Path(directory).expanduser().resolve()
    pointer = MAPS / "current.json"
    if directory is None and pointer.is_file():
        name = json.loads(pointer.read_bytes())["directory"]
        if not isinstance(name, str) or not name or name in (".", "..") or Path(name).name != name:
            raise ValueError("Invalid default map directory in map/current.json")
        folder = MAPS / name
    model = folder / "sparse/0"
    bank = folder / "orb_global.npz"
    refill = folder / "refill_bank.npz"
    frozen = folder / "frozen.json"
    background = folder / "reference.png"
    coordinates = folder / "coordinates.json"

    required = [frozen, bank, refill, background, coordinates, model / "cameras.bin",
                model / "images.bin", folder / "sift/index.json", folder / "sift/sources.json"]
    extra = ["--refill", str(refill)]
    supplement = folder / "supplemental.npz"
    if supplement.exists() or (folder / "supplemental").exists():
        required.extend((supplement, folder / "supplemental/current"))
        extra.extend(("--relocalization-bank", str(supplement)))
    for path in required:
        if not path.is_file() or path.stat().st_size == 0:
            raise ValueError(f"地图文件缺失或为空：{path}")
    reference = json.loads(frozen.read_bytes())["reference_file"]
    return MapFiles(folder, model, bank, "both", tuple(extra), background, coordinates, reference)
