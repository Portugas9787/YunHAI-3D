"""Build a single-walk or fused multi-recording map for navi.py."""
import argparse
from datetime import datetime
import json
import os
from pathlib import Path
import sqlite3
import sys
import tempfile
import uuid

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "app"))
from phone_pair_tools import map_store

DEMO = ("map_turn_around.mp4", "video5.mp4", "video6.mp4", "video1.mp4", "video2.mp4",
        "video3.mp4", "video4.mp4", "map_slow.mp4", "map_slow_around.mp4",
        "map_pillar.mp4", "map_tv.mp4", "video7.mp4")


def main(*, open_browser=True):
    parser = argparse.ArgumentParser(description="从 RGB 录像建图。第一段定义从 A 到 B 的固定路线。")
    parser.add_argument("videos", nargs="*", type=map_store.resolve_video, help="录像编号、文件名或路径")
    parser.add_argument("--rebuild-demo", action="store_true", help="从随附的 12 段原片重新建图")
    parser.add_argument("--preview", action=argparse.BooleanOptionalAction, default=False, help="查看建图进度窗口")
    parser.add_argument("--dense", action="store_true", help="使用多视角测量细化参考底图")
    parser.add_argument("--keep-reconstruction", action="store_true", help="同时保存完整的 COLMAP 模型、特征数据库和参考照片")
    parser.add_argument("--output", type=Path, help="保存到指定的新目录，保留原来的默认地图")
    args = parser.parse_args()
    sources = args.videos
    if args.rebuild_demo:
        if sources:
            parser.error("--rebuild-demo 已指定 12 段录像，请勿同时传视频参数。")
        sources = [map_store.VIDEOS / name for name in DEMO]
        missing = [v.name for v in sources if not v.is_file()]
        if missing:
            parser.error("缺少演示原片：" + ", ".join(missing))
    if not sources:
        parser.error("请指定一段或多段视频，或使用 --rebuild-demo。")
    if len({v.name.casefold() for v in sources}) != len(sources):
        parser.error("每段建图录像需要有不同的文件名。")

    destination = args.output.resolve() if args.output else map_store.MAPS / (
        f"walk-{datetime.now():%Y%m%d-%H%M%S}-{uuid.uuid4().hex[:8]}")
    if destination.exists():
        parser.error(f"请选择尚不存在的输出目录：{destination}")

    from builder.assets import build_assets
    from builder.reference_geometry import build_reference

    preview = None
    if args.preview:
        from builder.preview import MapPreview
        try:
            preview = MapPreview(sources[0], open_browser=open_browser)
        except (OSError, RuntimeError) as error:
            print(f"预览启动失败，继续建图。{error}", file=sys.stderr)
    observe = preview.update if preview else None
    try:
        destination.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(dir=destination.parent, prefix=".building-") as tmp:
            tmp = Path(tmp)
            raw, ready = tmp / "raw", tmp / "ready"
            raw.mkdir()
            if len(sources) == 1:
                build_reference(sources[0], raw, observer=observe)
            else:
                from builder.multi_geometry import build_multi_reference
                build_multi_reference(sources, raw, observer=observe)
            build_assets(raw, ready, dense=args.dense, observer=observe)
            map_store.read_map(ready)
            if args.keep_reconstruction:
                # Keep the inspected COLMAP reconstruction in addition to the fast navigation assets.
                # The DB and its committed pages must travel together when the map is moved.
                connection = sqlite3.connect(raw / "database.db")
                try:
                    if connection.execute("PRAGMA wal_checkpoint(TRUNCATE)").fetchone()[0]:
                        raise RuntimeError("重建数据库仍有未写回的数据，请稍后重试。")
                finally:
                    connection.close()
                reconstruction = ready / "reconstruction"
                reconstruction.mkdir()
                for name in ("images", "sparse", "database.db", "frames.csv"):
                    (raw / name).rename(reconstruction / name)
            ready.rename(destination)
            if not args.output:
                pointer = tmp / "current.json"
                pointer.write_text(json.dumps({"directory": destination.name}), encoding="utf-8")
                os.replace(pointer, map_store.MAPS / "current.json")
            if preview:
                preview.finish(destination)
        print(f"建图完成：{destination}", flush=True)
        if args.output:
            print(f'使用此图：navi.py <video> --map "{destination}"', flush=True)
        return 0
    except (OSError, RuntimeError, ValueError, KeyboardInterrupt) as error:
        message = "建图已取消。" if isinstance(error, KeyboardInterrupt) else f"建图失败：{error}"
        print(message, file=sys.stderr)
        if preview:
            preview.update("error", message=message)
        return 130 if isinstance(error, KeyboardInterrupt) else 1
    finally:
        if preview:
            preview.close()


if __name__ == "__main__":
    raise SystemExit(main())
