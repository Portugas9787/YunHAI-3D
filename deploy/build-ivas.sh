#!/usr/bin/env bash
set -euo pipefail
repo=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)
source_dir="$repo/services/guide/spatial_audio"
ivas_root=${IVAS_ROOT:-$repo/../ivas-codec}
native=${YUNHAI_IVAS_NATIVE_DIR:-$repo/build/ivas-native}
web=${YUNHAI_IVAS_WEB_DIR:-$repo/build/ivas-web}

cmake -S "$source_dir" -B "$native" -DIVAS_ROOT="$ivas_root" -DCMAKE_BUILD_TYPE=Release
cmake --build "$native" --config Release --target yunhai_ivas --parallel "${MAX_JOBS:-4}"
emcmake cmake -S "$source_dir" -B "$web" -DIVAS_ROOT="$ivas_root" -DCMAKE_BUILD_TYPE=Release
cmake --build "$web" --target yunhai_ivas --parallel "${MAX_JOBS:-4}"
