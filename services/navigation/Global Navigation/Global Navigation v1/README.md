# Global Navigation v1

使用 RGB 视频定位，在已确认的步道路网上从当前位置规划到终点。三栏页面显示实时视频、全局路网、当前位置及导航方向。

## 安装和运行

在仓库根目录拉取地图和录像的 Git LFS 文件，然后进入全局导航目录。环境为 Windows x64 和 Python 3.12。

```powershell
git lfs install
git lfs pull
cd 'services/navigation/Global Navigation/Global Navigation v1'
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install --only-binary=:all: -r requirements.txt
.\.venv\Scripts\python.exe navi.py 8
```

也可以在本目录双击 `Start-Navigation.cmd`，或用 `navi.py` 传入录像的完整路径。在页面选择视频并点「开始导航」。使用「新开窗口」可同时运行另一路回放。

默认地图由 `map/current.json` 选择。当前版本是 `map/channel_navigation_video10_aligned_20261211/`。`video10` 参与了此地图构建，`video7`、`video8`、`video9` 是留出录像。页面也会列出同仓库固定路线版的录像。

## 构建新地图

第一段原片从入口走到期望的终点。其他原片可补充不同方向、分岔和通道。

```powershell
.\.venv\Scripts\python.exe map.py .\videos\route_sample1.mp4 .\videos\route_sample2.mp4 --output .\map\new-site-01 --keep-reconstruction
.\.venv\Scripts\python.exe navi.py 8 --map .\map\new-site-01
```

[建图、补图与回归流程](docs/MAPPING_PIPELINE.md)说明采集、候选地图验收和已验证的优化方法。试验脚本所需的中间数据由对应建图或评测步骤生成。

## 目录

| 路径 | 内容 |
|---|---|
| `map.py`、`app/builder/` | 多段 RGB 重建、步道路网与定位索引生成 |
| `navi.py`、`app/server.py`、`app/index.html` | 本地导航和三栏窗口 |
| `app/tracker/` | 特征匹配、位姿估计、光流跟踪和重定位 |
| `app/phone_pair_tools/` | 地图读取、导航规划、提示、多窗口会话 |
| `map/`、`videos/` | 当前运行地图及全局版录像 |
| `experiments/`、`tests/` | 补图、对照评测及回归测试 |
