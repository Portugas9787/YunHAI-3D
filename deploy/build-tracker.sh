#!/usr/bin/env bash
set -euo pipefail
repo=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)
native=$repo/services/guide/yunhai_ar
runtime=${YUNHAI_ORB_RUNTIME:-${XDG_DATA_HOME:-$HOME/.local/share}/yunhai-3d/orb}
prefix=$runtime/prefix
jobs=${MAX_JOBS:-2}
mkdir -p -- "$runtime/src" "$prefix"
checkout() {
    local url=$1 dir=$2 rev=$3
    if [[ ! -e "$dir" ]]; then
        git clone --no-checkout "$url" "$dir"
        git -C "$dir" checkout --detach "$rev"
    fi
    [[ "$(git -C "$dir" rev-parse HEAD)" == "$rev" ]] || { echo "Unexpected revision in $dir" >&2; exit 1; }
}
pangolin=$runtime/src/Pangolin
orb=$runtime/src/ORB_SLAM3
checkout https://github.com/stevenlovegrove/Pangolin.git "$pangolin" 73967b39ad2cf84245cf877ce0879dc0909d3be4
checkout https://github.com/UZ-SLAMLab/ORB_SLAM3.git "$orb" 4452a3c4ab75b1cde34e5505a36ec3f9edcdc4c4
for patch in orb-linux-build.patch orb-keep-map.patch; do
    if ! git -C "$orb" apply --reverse --check "$native/$patch" 2>/dev/null; then
        git -C "$orb" apply --check "$native/$patch"
        git -C "$orb" apply "$native/$patch"
    fi
done
cmake -S "$pangolin" -B "$runtime/pangolin-build" -DCMAKE_BUILD_TYPE=Release \
    -DCMAKE_INSTALL_PREFIX="$prefix" -DBUILD_EXAMPLES=OFF -DBUILD_TOOLS=OFF -DBUILD_TESTS=OFF -DBUILD_PANGOLIN_PYTHON=OFF
cmake --build "$runtime/pangolin-build" -j "$jobs"
cmake --install "$runtime/pangolin-build"
for dep in DBoW2 g2o Sophus; do
    options=()
    if [[ "$dep" == Sophus ]]; then options=(-DBUILD_TESTS=OFF -DBUILD_EXAMPLES=OFF); fi
    cmake -S "$orb/Thirdparty/$dep" -B "$runtime/build-$dep" -DCMAKE_BUILD_TYPE=Release "${options[@]}"
    cmake --build "$runtime/build-$dep" -j "$jobs"
done
if [[ ! -s "$orb/Vocabulary/ORBvoc.txt" ]]; then tar -xf "$orb/Vocabulary/ORBvoc.txt.tar.gz" -C "$orb/Vocabulary"; fi
cmake -S "$orb" -B "$runtime/orb-build" -DCMAKE_BUILD_TYPE=Release -DCMAKE_PREFIX_PATH="$prefix"
cmake --build "$runtime/orb-build" --target ORB_SLAM3 -j "$jobs"
cmake -S "$native" -B "$runtime/bridge" -DCMAKE_BUILD_TYPE=Release -DCMAKE_PREFIX_PATH="$prefix" -DORB_SLAM3_ROOT="$orb"
cmake --build "$runtime/bridge" -j "$jobs"
test -x "$runtime/bridge/yunhai_orb_host" && test -s "$orb/Vocabulary/ORBvoc.txt"
echo "Tracker ready at $runtime/bridge/yunhai_orb_host"
