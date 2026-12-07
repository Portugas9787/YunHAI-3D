# YunHAI 3D

把一段单人视频制作成可播放的动态 3D 人物，再让它出现在手机或电脑摄像头拍到的场景里。访客在浏览器里打开「语音对话」与助手交流，打开「视频通话」和「AR导览」后，可以看到人物站在识别到的地面上。用户移动镜头时，服务依据相机位姿重新渲染人物。助手开口、停止或被打断时，动作播放会相应切换。

```mermaid
flowchart LR
    A[单人视频] --> B[多视角生成与 4DGS 重建]
    B --> C[人物模型分段与同步音轨]
    C --> D[GPU 导览渲染]
    E[手机或电脑浏览器] -->|相机画面| D
    D -->|合成画面| E
    E <-->|语音与文字| F[实时语音网关]
    F <-->|任务与结果| G[业务助手]
```

## 在 Linux GPU 服务器上搭建

准备一段有使用权的单人视频、一台 NVIDIA CUDA 服务器、可调用实时语音模型的百炼账号，以及手机可以访问的 HTTPS 地址。生成环境使用 Python 3.11，业务助手使用 Python 3.12；网关可使用 Node.js 22.22.2 和 npm 10。生成流程还需要 FFmpeg、CUDA Toolkit、C++ 编译器以及经授权的 SMPL-X 文件。24 GB 显存是上游记录的一种多视角推理配置，分辨率、视角数与训练步数都会影响资源消耗。初次配置服务器可先按[系统依赖与版本检查](deploy/server-prerequisites.md)准备解释器和工具链。

```bash
git clone https://github.com/Portugas9787/YunHAI-3D.git
cd YunHAI-3D
```

1. **制作数字人。** 按[生成环境与模型准备](generation/README.md)安装固定版本的 4DAnyone、GPU 依赖和模型。激活生成环境，回到本仓库根目录，执行以下命令。将视频路径换成自己的素材；选择一个尚未创建的输出目录。

   ```bash
   VIDEO=/path/to/presenter.mp4
   ASSETS="$HOME/yunhai-assets/presenter"
   python generation/generate.py "$VIDEO" --plan
   python generation/generate.py "$VIDEO" --output "$ASSETS"
   ```

   完成后，`$ASSETS/segment_01/yunhai_4dgs.npz` 等文件保存人物模型，`$ASSETS/yunhai_audio.m4a` 保存对齐后的音轨。已有同格式资产时，可以跳过视频推理和训练。运行 AR 仍需上述 4DAnyone 源码、CUDA 工具链及渲染 Python 环境。

2. **安装业务助手。** 运行 `bash services/assistant/setup.sh` 安装服务。默认的完整部署会把第 3 步配置的百炼凭据用于后台任务和实时语音。如果这两项使用不同账号，或要接入其他工具，可参考[任务服务说明](services/assistant/README.md)。

3. **部署浏览器和实时导览。** 按[导览部署说明](deploy/README.md)依次安装网关、构建跟踪库、下载场景分割模型并配置 HTTPS。配置中的 `YUNHAI_MODEL_DIR` 填第 1 步输出的绝对路径，`DASHSCOPE_API_KEY` 填实时语音账号的密钥，`YUNHAI_PUBLIC_ORIGIN` 填手机实际访问的 HTTPS 地址。用部署说明里的 systemd 命令启动四个组件；前台调试时可以在四个终端分别运行 `bash deploy/guide.sh assistant`、`bash deploy/guide.sh ar`、`bash deploy/guide.sh voice` 和 `bash deploy/guide.sh https`。服务就绪后，运行 `python3 services/assistant/check.py` 检查后台接口。

4. **用手机或电脑体验。** 在服务器运行 `bash deploy/guide.sh pair team-phone`，用目标浏览器打开配对链接或扫描二维码，点击「连接并进入」。先点「语音对话」并授权麦克风，再点「视频通话」并授权相机，最后开启「AR导览」。让镜头先稳住，对准有纹理的地面，再缓慢横移，等待地面定位。默认一个 AR worker 同时服务一路实时导览。

## 项目目录

| 目录 | 开发入口 |
| --- | --- |
| [generation/](generation/README.md) | 视频分段、多视角推理、4DGS 训练与音画对齐 |
| [services/guide/](services/guide/README.md) | 手机与桌面交互、语音网关扩展、相机跟踪、地面识别和人物合成 |
| [services/assistant/](services/assistant/README.md) | 后台任务、状态查询以及模型和工具接入 |
| [deploy/](deploy/README.md) | Linux 安装、TLS、设备配对和服务管理 |

## 检查部署

使用最早版云海开场白和走入画面的 4DGS 素材测试空间音频时，可按部署说明下载模型并配置本地导览。[IVAS 空间音频测试素材](deploy/README.md#本地测试素材)

在生成环境中运行 `python -m unittest discover -s generation -v`，可检查分段、音轨和模型时间轴。AR worker 就绪后，在安装了渲染依赖的环境中执行 `python tests/check_ar_stream.py`，可验证一帧摄像头格式的数据完整往返。使用 `--video /path/to/room.mp4 --require-avatar` 可进一步检查有地面纹理和横向位移的场景能否完成定位并输出人物帧。

模型权重由部署者按上游条款取得。生成环节的模型与人物使用条件见[生成说明](generation/README.md)，第三方组件来源见[依赖说明](THIRD_PARTY.md)。团队开发流程见[参与指南](CONTRIBUTING.md)。
