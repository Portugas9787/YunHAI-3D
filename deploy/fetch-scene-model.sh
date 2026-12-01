#!/usr/bin/env bash
set -euo pipefail
dir=${YUNHAI_SCENE_MODEL:-${XDG_DATA_HOME:-$HOME/.local/share}/yunhai-3d/scene-segformer}
revision=489d5cd81a0b59fab9b7ea758d3548ebe99677da
url=https://huggingface.co/nvidia/segformer-b0-finetuned-ade-512-512/resolve/$revision
mkdir -p -- "$dir"
stage=$(mktemp -d "$dir/.download.XXXXXXXX")
trap 'rm -f -- "$stage"/{config.json,preprocessor_config.json,model.safetensors}; rmdir -- "$stage"' EXIT
for f in config.json preprocessor_config.json model.safetensors; do
    curl -fsSL --retry 3 "$url/$f" -o "$stage/$f"
done
(cd "$stage" && echo '6ae39addd01de6b1b8bde2cf677d43a5cd733424b8d186de3f95d1c51fee23f9  model.safetensors' | sha256sum -c -)
[[ "$(git hash-object "$stage/config.json")" == ba9e66725a3c53aeff1e9fede9ed14e6800f76d5 ]]
[[ "$(git hash-object "$stage/preprocessor_config.json")" == 731939640bb201ce03c59a5b2d6bc1ee4f4162b3 ]]
for f in config.json preprocessor_config.json model.safetensors; do mv -- "$stage/$f" "$dir/$f"; done
echo "Scene model installed in $dir"
