# 准备 Ubuntu GPU 主机

以下示例使用 Ubuntu 22.04 x86-64。已配置这些工具的服务器可以直接执行末尾的版本检查。

```bash
sudo apt-get update
sudo apt-get install -y git curl ca-certificates xz-utils ffmpeg python3-venv build-essential cmake openssl
```

如果系统没有 Python 3.11 和 3.12，可以使用 uv 安装这两个解释器。后续创建的生成环境和任务环境彼此独立。[uv 的 Python 安装说明](https://docs.astral.sh/uv/guides/install-python/)

```bash
tools="$HOME/.local/share/yunhai-3d/tools"
mkdir -p "$tools"
python3 -m venv "$tools/bootstrap"
"$tools/bootstrap/bin/python" -m pip install uv
"$tools/bootstrap/bin/uv" python install 3.11 3.12
export PATH="$HOME/.local/bin:$PATH"
```

如果服务器还没有受支持的 Node，可以安装以下固定的 x86-64 发行版。其他 CPU 架构请选对应的官方发行包。[Node.js 发行目录](https://nodejs.org/dist/v24.15.0/)

```bash
tools="$HOME/.local/share/yunhai-3d/tools"
mkdir -p "$tools"
(
  set -eu
  cd "$tools"
  name=node-v24.15.0-linux-x64
  curl -fSLO "https://nodejs.org/dist/v24.15.0/$name.tar.xz"
  curl -fsSL https://nodejs.org/dist/v24.15.0/SHASUMS256.txt -o node-checksums.txt
  awk -v file="$name.tar.xz" '$2 == file' node-checksums.txt | sha256sum -c -
  tar -xf "$name.tar.xz"
)
export PATH="$tools/node-v24.15.0-linux-x64/bin:$PATH"
```

将所需的 PATH 设置加入部署用户的 shell 环境，systemd 部署时将 `command -v node` 给出的绝对路径写入 `guide.env` 的 `YUNHAI_NODE`。GPU 主机还需要可用的 NVIDIA 驱动，以及与所选 PyTorch CUDA 构建匹配的 CUDA Toolkit。若只安装了驱动，先按 NVIDIA 的发行版说明安装开发工具链并配置 `CUDA_HOME` 和 `PATH`。[NVIDIA Linux 安装指南](https://docs.nvidia.com/cuda/cuda-installation-guide-linux/)

```bash
python3.11 --version
python3.12 --version
node --version
npm --version
ffmpeg -version
nvidia-smi
nvcc --version
```

所有检查通过后，返回[主流程](../README.md#在-linux-gpu-服务器上搭建)。
