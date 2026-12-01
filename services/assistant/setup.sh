#!/usr/bin/env bash
set -euo pipefail

if [[ $# -gt 1 || (${1:-} != "" && ${1:-} != "--source-only") ]]; then
    echo "Usage: bash setup.sh [--source-only]" >&2
    exit 2
fi

revision=a8eeacb5a588d853601c95a3b37b7a5e69bbe410
data_dir="${XDG_DATA_HOME:-$HOME/.local/share}/yunhai-3d"
checkout="${YUNHAI_ASSISTANT_ROOT:-$data_dir/assistant-agent}"
venv="${YUNHAI_ASSISTANT_VENV:-$data_dir/assistant-venv}"
upstream=https://github.com/max-star-rgb/assistant_agent.git

mkdir -p -- "$(dirname -- "$checkout")"
if [[ ! -e $checkout ]]; then
    temp=$(mktemp -d -- "${checkout}.install.XXXXXX")
    trap 'rm -rf -- "$temp"' EXIT
    git -C "$temp" init -q
    git -C "$temp" remote add origin "$upstream"
    git -C "$temp" fetch --depth=1 origin "$revision"
    git -C "$temp" checkout --quiet --detach FETCH_HEAD
    mv -T -- "$temp" "$checkout"
    trap - EXIT
fi
if [[ $(git -C "$checkout" rev-parse --verify HEAD) != "$revision" ]]; then
    echo "The selected assistant checkout must be at $revision. Set YUNHAI_ASSISTANT_ROOT to a new path to install a separate copy." >&2
    exit 1
fi
printf 'Assistant source: %s\n' "$checkout"
if [[ ${1:-} == "--source-only" ]]; then exit 0; fi

if [[ ! -x "$venv/bin/python" ]]; then
    "${PYTHON:-python3.12}" -m venv "$venv"
fi
# Use the upstream package versions as constraints. Pip installs only the
# dependencies selected by the service, even when the lock lists GPU extras.
"$venv/bin/python" -m pip install \
    --constraint <(sed -n '/^[A-Za-z0-9_.-]*==/p' "$checkout/requirements.txt") \
    -e "$checkout[agent-server-dev]" Pillow
printf 'Assistant environment: %s\n' "$venv"
