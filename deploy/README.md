# 在 Linux 上运行 YunHAI 3D

以下命令都从仓库根目录运行。完整部署使用同一台 Linux 主机。需要 Git、Bash、OpenSSL、curl、Node 22.22.2+（22.x）或 24.15+（24.x）和 npm 10+。GPU、CUDA 与 Python 环境按[角色生成说明](../generation/README.md)配置。服务器只对访客开放 HTTPS 入口。

| 进程 | 默认监听 | 用途 |
| --- | --- | --- |
| Assistant Agent | 127.0.0.1:8088 | 业务任务、工具和会话服务 |
| 语音 Gateway | 127.0.0.1:3101 | 桌面网页、本机配对管理与语音会话 |
| 媒体服务 | 127.0.0.1:8081 | 媒体协议接入 |
| AR worker | 127.0.0.1:8766 | 相机跟踪与动态高斯渲染 |
| 手机与远程桌面 HTTPS | 0.0.0.0:3443 | 已配对浏览器的网页、语音及导览 |

## 安装网关

1. 按[业务后端说明](../services/assistant/README.md)安装 Assistant Agent。使用下文的 assistant 启动项时，业务模型默认通过 Qwen 读取同一份 DASHSCOPE_API_KEY；如需独立凭据可在 guide.env 中指定 QWEN_API_KEY。可选工具请按后端说明另行配置。
2. 安装语音和网页集成，再建立当前用户的运行配置。

```bash
bash deploy/setup-guide.sh
install -d -m 700 "$HOME/.config/yunhai-3d"
test -e "$HOME/.config/yunhai-3d/guide.env" || install -m 600 deploy/guide.env.example "$HOME/.config/yunhai-3d/guide.env"
```

首次编辑 `~/.config/yunhai-3d/guide.env`，填入 `DASHSCOPE_API_KEY`。示例使用千问 AI 平台按量付费接口，对应 `sk-ws-` 开头的密钥。实时语音通过 `QWEN_AUDIO_REALTIME_BASE_URL=wss://maas.qianwenaiapi.com/api-ws/v1/realtime` 连接，文本记忆接口为 `QWEN_AUDIO_MEMORY_BASE_URL=https://maas.qianwenaiapi.com/compatible-mode/v1`。使用阿里云百炼业务空间时，按账号地域将这些地址换成该业务空间的官方接口。系统音色或自有音色可以通过 `QWEN_OMNI_REALTIME_VOICE` 设置。若已通过 nvm 安装 Node，为 systemd 配置 `YUNHAI_NODE` 的绝对路径。[千问实时接口](https://platform.qianwenai.com/docs/api-reference/real-time-multimodal/websocket-access) · [百炼实时接口](https://help.aliyun.com/zh/model-studio/realtime)

网页和手机共用服务端的按量付费凭据。请在所用平台确认业务空间能调用 `qwen3.5-omni-flash-realtime`。Token Plan 的订阅密钥仅供编程和智能体工具交互使用，不适用于共享导览后端。[千问平台密钥](https://platform.qianwenai.com/docs/api-reference/preparation/api-key) · [百炼业务空间密钥](https://help.aliyun.com/zh/model-studio/get-api-key) · [Token Plan 使用范围](https://help.aliyun.com/zh/model-studio/token-plan-permissions-and-usage)

**更换已有密钥。** 在服务器上编辑上述 `guide.env` 中的 `DASHSCOPE_API_KEY`。若单独配置了 `QWEN_API_KEY`，业务助手继续使用其独立凭据。使用 systemd 的部署执行 `systemctl --user restart yunhai-guide@voice`；业务助手共用本次更换的密钥时，同时重启 `yunhai-guide@assistant`。前台部署则重新启动相应进程。用已配对的浏览器发起一次语音对话，收到语音回复即可验证新凭据。Git 仓库中的 `deploy/guide.env.example` 保持空值。

更换账号或业务空间后，请确认新凭据能访问 `QWEN_OMNI_REALTIME_VOICE` 指定的复刻音色。先留空使用模型默认音色可验证语音链路；云海自有音色需在新账号下准备并填入对应音色 ID。Windows 已有部署由 `Start-Yunhai.ps1` 读取当前用户的 `%LOCALAPPDATA%\YunhaiGuide\assistant-deployment.dpapi` 加密配置，更新其中 `voice.DASHSCOPE_API_KEY` 后重新启动导览。业务助手共用该凭据时同步更新 `backend.QWEN_API_KEY`。

若调整业务后端端口，需同时设置 ASSISTANT_AGENT_SERVER_PORT 和 ASSISTANT_AGENT_URL。语音与媒体端口须不同，取值为 1024 至 65535，并避开 8088 和其他已用端口。

如需将同一凭据同步到团队仓库的 GitHub Actions Secret，可用已获该仓库 Secrets 写权限的 GitHub CLI 运行以下 Bash 命令。它从当前部署配置读取密钥，通过标准输入交给 CLI。再次运行可更新同名 Secret。

```bash
(
  set +x
  set -eu
  source "${YUNHAI_CONFIG:-${XDG_CONFIG_HOME:-$HOME/.config}/yunhai-3d/guide.env}"
  : "${DASHSCOPE_API_KEY:?请先填写服务器语音密钥}"
  printf '%s' "$DASHSCOPE_API_KEY" | gh secret set DASHSCOPE_API_KEY --repo Portugas9787/YunHAI-3D
)
```

默认安装目录为 `~/.local/share/yunhai-3d/guide`，上游 checkout 默认为同级的 `assistant-agent`。可在运行安装器前通过 `YUNHAI_GUIDE_RUNTIME` 与 `YUNHAI_ASSISTANT_ROOT` 指定绝对路径，并在 guide.env 中保留同样的设置。安装器基于上游固定提交导出一份运行副本，使用锁文件安装 Node 依赖。每次更新项目后重新执行安装器并重启服务。

## 准备 AR

先完成[角色模型生成](../generation/README.md)。将 `YUNHAI_MODEL_DIR` 设为包含 `segment_01/yunhai_4dgs.npz` 的输出目录，后续编号分段会按序加载。可选的 `yunhai_audio.m4a` 放在输出目录，或用 `YUNHAI_AUDIO` 指定小于 2 MiB 的 AAC/M4A 文件。省略音轨可以静音开启导览，语音回答仍会驱动人物动画。

在 Ubuntu 22.04 上安装 CMake、C++ 编译器及原生依赖，再构建 Pangolin、ORB-SLAM3 和进程间跟踪接口。固定的 ORB 源码自带压缩词典；脚本对同一版本应用补丁、解压词典并编译 bridge。显存、内存、磁盘余量需满足自己的模型规模。内存较小时使用 `MAX_JOBS=1`。

```bash
sudo apt-get update
sudo apt-get install -y build-essential cmake git libeigen3-dev libopencv-dev \
  libboost-serialization-dev libssl-dev libgl1-mesa-dev libglew-dev libepoxy-dev libx11-dev \
  libwayland-dev wayland-protocols libxkbcommon-dev libegl1-mesa-dev libglx-dev
MAX_JOBS=2 bash deploy/build-tracker.sh
bash deploy/fetch-scene-model.sh
"$HOME/.venvs/yunhai-4dgs/bin/python" -m pip install -r services/guide/yunhai_ar/requirements.txt
```

跟踪器默认写到 `~/.local/share/yunhai-3d/orb`，SegFormer 写到同级 `scene-segformer`。如已有依赖，可配置 `YUNHAI_ORB_HOST`、`YUNHAI_ORB_VOCABULARY`、`YUNHAI_SCENE_MODEL`。渲染进程默认读取 `~/.local/share/yunhai-3d/4DAnyone` 以及 `~/.venvs/yunhai-4dgs/bin/python`，也可设置 `YUNHAI_4DANYONE_ROOT` 和 `YUNHAI_RENDER_PYTHON`。GPU 环境需要正确的 CUDA_HOME、nvcc 路径和 PyTorch CUDA 构建，首次渲染可能编译 CUDA 扩展。配置箱体或场地时可通过 `YUNHAI_CAMERA_HEIGHT`（米）与 `YUNHAI_FOCAL_FACTOR` 调整标定近似值。

## 配置浏览器 HTTPS

**使用域名**。为服务器域名配置 DNS，将 TLS 证书链和私钥路径填写到 `YUNHAI_TLS_CERT`、`YUNHAI_TLS_KEY`。例如公网访问 `https://guide.example.org:3443` 时，`YUNHAI_PUBLIC_ORIGIN` 应与这个地址一致，`YUNHAI_HTTPS_PORT=3443`。端口 443 可由管理员通过已有的四层转发映射到本机 3443，此时公开 origin 写为 `https://guide.example.org`。证书更新后重启 HTTPS 服务。

**使用局域网 IP**。替换下面的 `LAN_IP` 为服务器实际 IPv4 地址，创建仅用于现场演示的 CA 和含 IP SAN 的服务证书。通过可信渠道把 `yunhai-ca.cer` 安装并信任到参与设备，私钥保留在服务器。Android 或鸿蒙通过凭据设置安装 CA，iPhone 安装描述文件后在「证书信任设置」中开启完全信任。然后设置 `YUNHAI_PUBLIC_ORIGIN=https://实际IP:3443` 并让手机连接同一网络。

```bash
bash deploy/make-lan-cert.sh LAN_IP
```

## 启动与配对

在四个终端中分别启动这些进程。已有独立运行的业务后端时，沿用该进程即可。若只使用文字和语音，将配置里的 `YUNHAI_AR_WORKER_PORT` 设为 0，运行 assistant、voice 和 https。

```bash
bash deploy/guide.sh assistant
bash deploy/guide.sh ar
bash deploy/guide.sh voice
bash deploy/guide.sh https
```

桌面本机可打开 [http://127.0.0.1:3101](http://127.0.0.1:3101)。在服务器新终端给一个设备签发配对码，访客用手机系统浏览器扫码并点击「连接并进入」。远程桌面浏览器也使用配对码中的同一个 HTTPS 域名/IP 和端口。使用「语音对话」时允许麦克风，使用「视频通话」和「AR导览」时允许相机。

```bash
bash deploy/guide.sh pair "访客设备"
```

持续运行时，可用以下四个 systemd 用户服务接管上述进程。先结束占用相同端口的前台实例。服务读取 `~/.config/yunhai-3d/guide.env`，写入用户态的状态目录。若主机需要在用户退出会话后继续工作，管理员可为运行用户启用 systemd linger。查看日志用 `journalctl --user -u yunhai-guide@ar -f`。

```bash
bash deploy/install-user-services.sh
systemctl --user enable --now yunhai-guide@assistant yunhai-guide@ar yunhai-guide@voice yunhai-guide@https
systemctl --user status yunhai-guide@assistant yunhai-guide@ar yunhai-guide@voice yunhai-guide@https
```

安装后可以运行隔离的配对测试。该测试使用一次性证书和设备身份，启动真实网关和 HTTPS 服务，完成授权和导览 WebSocket 帧往返。业务服务和 GPU 输出由测试桩提供。实际模型、说话打断和实景定位可用已配对浏览器试用。

```bash
node --test services/guide/test/pairing.test.mjs
```

## IVAS 数字人空间音频

将带有 `sdk/` 的 IVAS PC 参考代码放在仓库同级的 `ivas-codec/` 目录，或用
`IVAS_ROOT` 指定其路径。激活 Emscripten 环境后，用 CMake 构建服务端原生编解码桥和浏览器端
WebAssembly 编解码器。服务器使用 FFmpeg 解码开场音轨。IVAS 参考代码和编译产物的使用及分发适用其随附许可文件。

```bash
bash deploy/build-ivas.sh
bash deploy/setup-guide.sh
```

在 `guide.env` 中将 `YUNHAI_IVAS_LIBRARY` 设为
`build/ivas-native/libyunhai_ivas.so` 的绝对路径，重启 `ar`、`voice` 和 `https`。
更新过浏览器端代码后重新运行 `setup-guide.sh`。如果把 WebAssembly 输出到其他位置，
构建和安装时使用相同的 `YUNHAI_IVAS_WEB_DIR`。

浏览器使用现有的 `/api/realtime` WebSocket 建立一条双向 IVAS ISM 会话。协商完成后，
这条连接同时承载对话控制 JSON 和两方向的原始 RTP 二进制消息，每帧 20 ms，PT 96、RTP
时钟 16 kHz。两方向各有自己的 SSRC、序号和时钟。浏览器仍通过独立的 `/yunhai-ar/v1`
交换视频帧，服务端以会话标识将 AR 计算得到的位姿与音频关联。

- 浏览器将麦克风输入转成 48 kHz 单声道，用单对象 IVAS ISM 编码，元数据统一为正前方，
  方位角和仰角均为 0°、距离为 1 m。服务端解码并转换成千问接口接收的 16 kHz 单声道 PCM。
- 人物锚定后，服务端从录制音轨开始播报，收到千问回复时由服务端停止开场音轨并切到回复。
  两种音源共享一个下行 ISM 编码器和一个 SSRC。服务端每帧将嘴部估计点（锚点上方人物身高
  的 90%）转换到相机坐标系，计算方位、仰角和距离，暂时缺少有效位姿时使用正前方。
  浏览器使用 WebAssembly 解码为 48 kHz 双耳音频，再通过 Web Audio 播放。

清空 `YUNHAI_IVAS_LIBRARY` 并重启后可使用原有的普通语音与导览播放。

### 本地测试素材

`assets/spatial_audio_test/` 保存 2026 年 11 月首次重建时交付的两套云海 4DGS，供本地 IVAS 空间音频联调。

| 素材 | 模型目录 | 测试场景 |
| --- | --- | --- |
| Kling 5555 | [`kling_5555_opening`](../assets/spatial_audio_test/kling_5555_opening/) | 云海站立说开场白 |
| Kling 3880 | [`kling_3880_walk`](../assets/spatial_audio_test/kling_3880_walk/) | 第 1 段从画面左侧走入并站定，随后继续讲解 |

每套包含 `segment_01` 到 `segment_03` 的原始 `yunhai_4dgs.npz`。三个独立模型按顺序对应源视频的 0–5、5–10 和 10–15 秒，帧率为 24 FPS，相邻段共用一个边界帧。

安装 Git LFS 后，在仓库根目录执行 `git lfs pull --include="assets/spatial_audio_test/**"`。在 `guide.env` 中将 `YUNHAI_MODEL_DIR` 设为表中所选模型目录的绝对路径，再重启 `ar`、`voice` 和 `https`。音轨通过 `YUNHAI_AUDIO` 指定本地 AAC/M4A 文件。要检查口型与声音同步，使用所选素材的原始音轨。

### 编解码检查

以下检查可在没有 GPU、相机或语音账号的环境运行。测试在同一条下行 RTP 流内从开场切到回复，
检查时钟、序号和声像，也将浏览器 WASM 编码的上行样本交给服务端解码。

```bash
python3 tests/check_ivas_audio.py build/ivas-native/libyunhai_ivas.so --packets build/ivas-test-packets.bin
node tests/check_ivas_wasm.mjs build/ivas-web/yunhai-ivas.mjs build/ivas-test-packets.bin build/ivas-mic-test.bin
python3 tests/check_ivas_audio.py build/ivas-native/libyunhai_ivas.so --microphone-packets build/ivas-mic-test.bin
YUNHAI_TEST_IVAS=1 node --test services/guide/test/pairing.test.mjs
```
