#!/usr/bin/env bash
set -euo pipefail
repo=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)
assistant=${YUNHAI_ASSISTANT_ROOT:-${XDG_DATA_HOME:-$HOME/.local/share}/yunhai-3d/assistant-agent}
runtime=${YUNHAI_GUIDE_RUNTIME:-${XDG_DATA_HOME:-$HOME/.local/share}/yunhai-3d/guide}
revision=a8eeacb5a588d853601c95a3b37b7a5e69bbe410
if [[ ! -d "$assistant/.git" ]]; then
    bash "$repo/services/assistant/setup.sh" --source-only
fi
[[ "$(git -C "$assistant" rev-parse HEAD)" == "$revision" ]] || { echo 'Unexpected Assistant Agent revision' >&2; exit 1; }
mkdir -p -- "$runtime"
# Export the committed integration, independent of personal files in the checkout.
git -C "$assistant" archive "$revision:integrations/qwen_audio_agent" | tar -x -C "$runtime"
mkdir -p -- "$runtime/yunhai_ar"
cp -- "$repo/services/guide/src/"*.mjs "$runtime/src/"
cp -- "$repo/services/guide/yunhai_ar/"{frontend,ivas-audio}.js "$runtime/yunhai_ar/"
web_ivas=${YUNHAI_IVAS_WEB_DIR:-$repo/build/ivas-web}
if [[ -f "$web_ivas/yunhai-ivas.wasm" ]]; then
    cp -- "$web_ivas/"yunhai-ivas.{mjs,wasm} "$runtime/yunhai_ar/"
fi
node "$repo/deploy/prepare-guide.mjs" "$runtime"
(cd "$runtime" && npm ci --ignore-scripts --engine-strict --no-audit --no-fund)
echo "Installed guide in $runtime"
