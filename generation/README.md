# 从人物视频生成 AR 导览素材

`generate.py` 把一段单人视频重建为可由导览 worker 直接加载的动态高斯模型，并输出与动作同步的 AAC 音轨。多段建模沿用同一条视频时间轴。输入可以是自己拍摄的讲解、走动或手势动作视频。

## 配置 GPU 服务器

使用 Linux、Python 3.11、Git、FFmpeg（含 ffprobe 和 AAC 编码器）、C++ 编译器、NVIDIA 驱动及带 nvcc 的 CUDA Toolkit。上游报告在 24 GB 显存 GPU 上完成多视角推理。重建另需用于训练和编译 CUDA 扩展的空间，训练时长和磁盘用量随分段数、视角数及点数变化。[4DAnyone 推理测试](https://github.com/ant-research/4DAnyone/blob/1b5c707cfe7c7fda19d08f37a10e1c444c3299ef/docs/inference_performance.md)

先进入本仓库根目录。下面以与 CUDA 12.8 匹配的 PyTorch 构建为例。若服务器使用其他工具链，请选择同一 PyTorch 系列的匹配构建，并保证 nvcc 和宿主编译器可用。[PyTorch 官方安装组合](https://pytorch.org/get-started/previous-versions/)

```bash
export YUNHAI_PROJECT="$PWD"
export YUNHAI_4DANYONE_ROOT="${YUNHAI_4DANYONE_ROOT:-$HOME/.local/share/yunhai-3d/4DAnyone}"
mkdir -p "$(dirname "$YUNHAI_4DANYONE_ROOT")"
git clone https://github.com/ant-research/4DAnyone.git "$YUNHAI_4DANYONE_ROOT"
git -C "$YUNHAI_4DANYONE_ROOT" checkout --detach 1b5c707cfe7c7fda19d08f37a10e1c444c3299ef
git -C "$YUNHAI_4DANYONE_ROOT" submodule update --init third_party/GVHMR

python3.11 -m venv "$HOME/.venvs/yunhai-4dgs"
source "$HOME/.venvs/yunhai-4dgs/bin/activate"
cd "$YUNHAI_4DANYONE_ROOT"
python -m pip install --upgrade pip setuptools wheel
python -m pip install torch==2.8.0 torchvision==0.23.0 --index-url https://download.pytorch.org/whl/cu128
python -m pip install -r requirements.txt
python -m pip install packaging ninja
python -m pip install --no-build-isolation -r requirements-4dgs.txt
python -c 'import torch; assert torch.cuda.is_available(); print(torch.cuda.get_device_name(0), torch.version.cuda)'
nvcc --version
ffmpeg -version
ffprobe -version
```

在模型网站注册并取得 SMPL-X 授权后，运行下面两个上游安装命令。第一个命令支持交互式安装，也可用 `--archive_path=/path/to/models_smplx_v1_1.zip` 指定已获授权的官方模型包。首次推理、前景分割和训练可能按需继续下载资源。服务器需要访问对应的模型托管站点。[上游安装与下载说明](https://github.com/ant-research/4DAnyone/tree/1b5c707cfe7c7fda19d08f37a10e1c444c3299ef)

```bash
python scripts/download_smplx.py
python scripts/download_model.py
cd "$YUNHAI_PROJECT"
```

## 生成与接入

准备至少 121 帧、时间戳连续且人物全身清晰的视频。尽量让相机稳定，并确保开场讲解在最后一个视频帧前结束。下面的命令可从仓库根目录执行，把 `VIDEO` 指向服务器上的输入文件，把 `ASSETS` 指向期望创建的目录。

```bash
VIDEO="$HOME/videos/presenter.mp4"
ASSETS="$HOME/.local/share/yunhai-3d/assets/presenter"
python generation/generate.py "$VIDEO" --plan
python generation/generate.py "$VIDEO" --output "$ASSETS"
```

`--plan` 在 CPU 上读取实际视频帧，打印段数、采样帧率与总动作时长。默认每段生成 24 个视角并训练 100,000 步。可用 `--views 48` 做更密的环绕视角，也可用 `--steps` 调整训练预算。可通过 `CUDA_VISIBLE_DEVICES=0` 指定对当前进程可见的 GPU。

上游每段固定 121 帧。脚本以约五秒为目标，在整个输入的首尾视频帧之间等分区间并调整采样率，因此不足五秒的尾段也会体现在模型中。相邻段共享边界帧，播放时每段恰好跨 120 个帧间隔。声轨按同一首帧时间戳截取，保留录制时的音画偏移。短声轨末尾补静音，静音视频会得到等长静音轨。GPU 训练前会检查 AAC 能否装入导览 worker 的 2 MiB 音频消息。较长的录制可按不同导览场景分别生成。

成功后目录如下。一个短动作只有 `segment_01`，更长的动作依次增加段号。

```text
presenter/
├── segment_01/yunhai_4dgs.npz
├── segment_02/yunhai_4dgs.npz
└── yunhai_audio.m4a
```

将整个 `presenter/` 目录交给导览服务。worker 的 `--model` 接受按编号排列的 NPZ 列表，`--audio` 指向同目录的 M4A。单独预览一段可在生成环境中执行：

```bash
cd "$YUNHAI_4DANYONE_ROOT"
python reconstruct.py view --model "$ASSETS/segment_01/yunhai_4dgs.npz"
```

每次生成会把多视角视频、对应骨架、运行配置、训练检查点和轨迹留在 `<输出名>.work/<任务哈希>/segment_NN/`。使用 `--work-dir` 可改到容量充足的数据盘。因中断而重试时，使用相同输入和参数运行原命令，脚本会复用已完成的多视角并让上游恢复训练。成功交付后输出目录需要保持完整；如需制作另一个版本，请指定新的输出目录。

## 授权与验证

生成时使用固定版本的 4DAnyone 和其 GVHMR 子模块。上游模型、权重和依赖适用各自的许可。SMPL-X 的公开许可面向非商业研究、教育和艺术用途，商业部署须另行获得授权。默认启用的 Turbo 适配器适用 CC BY-NC-SA 4.0。上传、生成或发布前请确认已取得相关人物影像、配音以及预期用途所需的权利。[SMPL-X 许可](https://smpl-x.is.tue.mpg.de/modellicense.html) · [上游第三方许可与模型出处](https://github.com/ant-research/4DAnyone/blob/1b5c707cfe7c7fda19d08f37a10e1c444c3299ef/docs/THIRD_PARTY_NOTICES.md)

运行 CPU 自检需要 NumPy、FFmpeg 和 ffprobe。测试会临时生成输入，覆盖多段尾部、延迟音轨、静音输入和 NPZ 动作时钟。GPU 重建的运行结果可用上面的原生查看器检查。

```bash
cd "$YUNHAI_PROJECT/generation"
python -m unittest -v
```
