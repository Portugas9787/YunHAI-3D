# Python 任务服务

语音网关将需要后台执行的请求提交给 `assistant-business-v2`。服务负责创建任务、查询执行状态、交付结果及取消运行。网关还会读取服务配置的搜索能力与视觉记忆快照。默认配置使用模拟模型，可在 Linux 或 WSL 中离线完成业务流程测试。安装依赖时需要联网。

## 安装和启动

在工程根目录运行。需要 Git、Bash 和支持 `venv` 的 Python 3.12。

```bash
bash services/assistant/setup.sh
bash services/assistant/run.sh
```

安装器在 `${XDG_DATA_HOME:-$HOME/.local/share}/yunhai-3d/` 中创建 `assistant-agent/` 源码目录和 `assistant-venv/` 虚拟环境。语音网关与任务服务共用此源码目录。安装前可用 `PYTHON=/path/to/python3.12` 指定解释器，用 `YUNHAI_ASSISTANT_ROOT` 和 `YUNHAI_ASSISTANT_VENV` 更改安装位置。安装、启动和网关接入时请使用一致的路径。已有环境可通过 `YUNHAI_ASSISTANT_PYTHON` 指定装好依赖的 Python。

服务默认监听 `127.0.0.1:8088`。在第二个终端检查可用能力，或向模拟模型提交一条实际任务。

```bash
python3 services/assistant/check.py
data_dir="${XDG_DATA_HOME:-$HOME/.local/share}/yunhai-3d"
checkout="${YUNHAI_ASSISTANT_ROOT:-$data_dir/assistant-agent}"
venv="${YUNHAI_ASSISTANT_VENV:-$data_dir/assistant-venv}"
"$venv/bin/python" "$checkout/scripts/agent_cli.py" --server http://127.0.0.1:8088 "介绍一下这个导览服务"
```

网关的 `ASSISTANT_AGENT_URL` 应指向任务服务的本机 HTTP 地址。若调整 `ASSISTANT_AGENT_SERVER_PORT`，请同步修改网关地址。端口面向同机进程，手机通过语音网关的 HTTPS 入口访问。原生任务状态和本地文件由上游服务按其运行配置管理。

## 接入真实模型与工具

在启动后端的终端中设置模型供应商信息，再运行 `run.sh`。以下示例由环境接收自己的百炼凭据。

```bash
export MULTIMODAL_AGENT_PROVIDER_MODE=real
export MULTIMODAL_AGENT_CHAT_PROVIDER=qwen
export QWEN_CHAT_MODEL=qwen-plus
read -rsp 'DashScope API key: ' QWEN_API_KEY; echo
export QWEN_API_KEY
bash services/assistant/run.sh
```

真实任务会使用所选供应商并按账户计费。语音网关的实时模型凭据需按网关文档单独配置。搜索需要在上游 MCP 配置中启用并连接百炼搜索工具。视觉归档和长期视觉召回需要单独的视觉记忆服务。执行 `check.py` 可查看当前搜索与视觉记忆状态。

## 运行时来源

安装器直接获取上游 V2 提交 `a8eeacb5a588d853601c95a3b37b7a5e69bbe410`，包括其 Python 依赖声明、运行时提示词、语音网关集成与工具配置示例。它会保留现有工作树，并校验所选提交。只需要上游源码时使用 `bash services/assistant/setup.sh --source-only`。[assistant_agent 固定版本](https://github.com/max-star-rgb/assistant_agent/tree/a8eeacb5a588d853601c95a3b37b7a5e69bbe410)
