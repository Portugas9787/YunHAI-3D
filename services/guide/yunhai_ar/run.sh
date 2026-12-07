#!/usr/bin/env bash
set -euo pipefail
here=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
data=${XDG_DATA_HOME:-$HOME/.local/share}/yunhai-3d
project=${YUNHAI_4DANYONE_ROOT:-$data/4DAnyone}
orb=${YUNHAI_ORB_RUNTIME:-$data/orb}
python=${YUNHAI_RENDER_PYTHON:-$HOME/.venvs/yunhai-4dgs/bin/python}
models=${YUNHAI_MODEL_DIR:?Set YUNHAI_MODEL_DIR to the generated character directory}
shopt -s nullglob
segments=("$models"/segment_*/yunhai_4dgs.npz)
if [[ ${#segments[@]} == 0 ]]; then echo 'No segment_*/yunhai_4dgs.npz files found' >&2; exit 2; fi
audio=()
if [[ -n "${YUNHAI_AUDIO:-}" ]]; then audio=(--audio "$YUNHAI_AUDIO"); fi
ivas=()
if [[ -n "${YUNHAI_IVAS_LIBRARY:-}" ]]; then ivas=(--ivas-library "$YUNHAI_IVAS_LIBRARY"); fi
port=${YUNHAI_AR_WORKER_PORT:-8766}
[[ "$port" != 0 ]] || { echo 'Set YUNHAI_AR_WORKER_PORT to a free port, e.g. 8766' >&2; exit 2; }
export PYTHONPATH="$project${PYTHONPATH:+:$PYTHONPATH}"
export LD_LIBRARY_PATH="$orb/prefix/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
export MAX_JOBS=${MAX_JOBS:-2} OMP_NUM_THREADS=${OMP_NUM_THREADS:-2}
exec "$python" -u "$here/worker.py" --port "$port" --model "${segments[@]}" "${audio[@]}" "${ivas[@]}" \
  --scene-model "${YUNHAI_SCENE_MODEL:-$data/scene-segformer}" \
  --orb-host "${YUNHAI_ORB_HOST:-$orb/bridge/yunhai_orb_host}" \
  --vocabulary "${YUNHAI_ORB_VOCABULARY:-$orb/src/ORB_SLAM3/Vocabulary/ORBvoc.txt}" \
  --focal-factor "${YUNHAI_FOCAL_FACTOR:-0.90}" --camera-height "${YUNHAI_CAMERA_HEIGHT:-1.5}"
