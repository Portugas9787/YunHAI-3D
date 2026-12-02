# Fixed-Route Navigation v1

本目录保存的是 **固定路线导航 v1**：沿提前录制并确定的 A 到 B 路线，实时定位用户的位置与朝向，并给出前进、转弯、转身和到达提示。它不是允许用户任意行走并自动重新规划路径的全局导航。

后续全局导航将作为另一套独立实现开发；本版本保留作为固定路线导航，不混用两套功能与验收结果。目前本目录保持独立运行，尚未接入 YunHAI-3D 的设备、语音或渲染接口。

用 RGB 视频建图，在三栏窗口中实时显示镜头的位置、朝向和固定路线导航提示。仓库提供一张可直接使用的展位地图和用于重建它的 12 段录像。建图和导航均可在 CPU 上运行。

## 首次安装

在 Windows x64 上安装 **64 位 Python 3.12**、Git 和 Git LFS，然后在 PowerShell 运行以下命令。[Python for Windows](https://www.python.org/downloads/windows/) · [Git for Windows](https://gitforwindows.org/) · [Git LFS](https://git-lfs.com/)

```powershell
git lfs install
git clone https://github.com/Portugas9787/YunHAI-3D.git
cd "YunHAI-3D/services/navigation/Fixed-Route Navigation/Fixed-Route Navigation v1"
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install --only-binary=:all: -r requirements.txt
```

创建环境前可用 `python --version` 确认版本。如果默认 Python 不是 3.12，可用 `py -3.12 -m venv .venv`。如果克隆时跳过了大文件，在仓库目录运行 `git lfs pull` 下载地图和录像；依赖装好、数据下载完整后即可离线运行。

## 导航

在 `services/navigation/Fixed-Route Navigation/Fixed-Route Navigation v1/` 目录双击 `Start-Navigation.cmd`，默认播放 Video 5。以下命令也在该目录运行。要播放 Video 7，运行：

```powershell
.\Start-Navigation.cmd 7
```

也可以输入自己的录像，或指定要使用的地图：

```powershell
.\.venv\Scripts\python.exe navi.py "D:\Clips\test.mp4"
.\.venv\Scripts\python.exe navi.py 7 --map map
```

## 建图

单段建图、多段融合建图、用随附的 12 段原片重建，分别用以下命令。三个示例可独立运行。

```powershell
.\.venv\Scripts\python.exe map.py "D:\Clips\walk.mp4" --preview
.\.venv\Scripts\python.exe map.py "D:\Clips\route.mp4" "D:\Clips\side.mp4"
.\.venv\Scripts\python.exe map.py --rebuild-demo
```

多段建图时，第一段定义入口 A 到终点 B 的路线，后续录像补充视角。使用同一镜头和固定焦距，各段应拍到重叠的静态物体。独立重建的坐标原点、尺度和地标编号可能变化。

建图成功后，新地图会成为导航默认地图。`--output "D:\Maps\trial"` 可另存到新目录并保留当前默认地图。`--dense` 可生成更稠密的显示底图，`--keep-reconstruction` 可保留完整 COLMAP 模型、特征数据库和参考照片。

## 项目目录

| 路径 | 用途 |
|---|---|
| `map.py`、`navi.py` | 建图、导航入口 |
| `app/` | 建图、跟踪、路线引导与三栏窗口源码 |
| `map/` | 随附地图、固定路线与定位索引 |
| `videos/` | 建图原片和回放预览 |
| `requirements.txt` | Python 依赖及对应版本 |
