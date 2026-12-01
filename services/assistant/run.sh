#!/usr/bin/env bash
set -euo pipefail

data_dir="${XDG_DATA_HOME:-$HOME/.local/share}/yunhai-3d"
checkout="${YUNHAI_ASSISTANT_ROOT:-$data_dir/assistant-agent}"
venv="${YUNHAI_ASSISTANT_VENV:-$data_dir/assistant-venv}"
python="${YUNHAI_ASSISTANT_PYTHON:-$venv/bin/python}"
if [[ ! -x $python || ! -f "$checkout/scripts/run_server.py" ]]; then
    echo 'Install the assistant with bash services/assistant/setup.sh first.' >&2
    exit 1
fi

export MULTIMODAL_AGENT_PROVIDER_MODE="${MULTIMODAL_AGENT_PROVIDER_MODE:-mock}"
export MEMORY_BACKEND="${MEMORY_BACKEND:-disabled}"
export MULTIMODAL_AGENT_MCP_ENABLED="${MULTIMODAL_AGENT_MCP_ENABLED:-0}"
export LANGSMITH_TRACING="${LANGSMITH_TRACING:-false}"
cd -- "$checkout"
exec "$python" scripts/run_server.py --host 127.0.0.1 \
    --port "${ASSISTANT_AGENT_SERVER_PORT:-8088}" --no-env-file --no-reload
