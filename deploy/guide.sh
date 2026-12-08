#!/usr/bin/env bash
set -euo pipefail
repo=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)
cfg=${YUNHAI_CONFIG:-${XDG_CONFIG_HOME:-$HOME/.config}/yunhai-3d/guide.env}
if [[ -f "$cfg" ]]; then set -a; source "$cfg"; set +a; fi
runtime=${YUNHAI_GUIDE_RUNTIME:-${XDG_DATA_HOME:-$HOME/.local/share}/yunhai-3d/guide}
node=${YUNHAI_NODE:-node}
state=${QWEN_AUDIO_STATE_DIR:-$HOME/.local/state/assistant_agent/qwen_audio}
export QWAUDIO_CONFIG_DIR="$state/config" QWAUDIO_DATA_DIR="$state/data"
export QWAUDIO_STATE_DIR="$state/state" QWAUDIO_CACHE_DIR="$state/cache"
case "${1:-}" in
  assistant)
    export MULTIMODAL_AGENT_CHAT_PROVIDER=${MULTIMODAL_AGENT_CHAT_PROVIDER:-qwen}
    export QWEN_API_KEY=${QWEN_API_KEY:-${DASHSCOPE_API_KEY:-}}
    exec bash "$repo/services/assistant/run.sh" ;;
  voice) exec "$node" "$runtime/src/start.mjs" ;;
  https) exec "$node" "$runtime/src/yunhai-ar-lan.mjs" ;;
  preview) exec "$node" "$runtime/src/start.mjs" --preview ;;
  pair)
    pair_port=${QWEN_AUDIO_PORT:-3101}
    if [[ "${YUNHAI_PREVIEW_PAIRED:-0}" == 1 ]]; then pair_port=${YUNHAI_PREVIEW_PORT:-3102}; fi
    exec "$node" "$runtime/node_modules/qwen-audio-agent/cli/bin/qwenaudio.mjs" gateway pair --url "http://127.0.0.1:$pair_port" --endpoint "${YUNHAI_PUBLIC_ORIGIN:?Set the public HTTPS origin}" --name "${2:-phone}" ;;
  ar) exec bash "$repo/services/guide/yunhai_ar/run.sh" ;;
  *) echo 'Usage: guide.sh {assistant|voice|https|pair [device name]|ar|preview}' >&2; exit 2 ;;
esac
