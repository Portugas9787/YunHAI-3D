#!/usr/bin/env bash
set -euo pipefail
repo=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)
unit=${XDG_CONFIG_HOME:-$HOME/.config}/systemd/user
bin=$HOME/.local/bin
mkdir -p "$unit" "$bin"
printf '#!/usr/bin/env bash\nexec /bin/bash %q "$@"\n' "$repo/deploy/guide.sh" > "$bin/yunhai-guide"
chmod 755 "$bin/yunhai-guide"
cat > "$unit/yunhai-guide@.service" <<'UNIT'
[Unit]
Description=YunHAI 3D guide (%i)
After=network-online.target
[Service]
Type=simple
ExecStart=%h/.local/bin/yunhai-guide %i
Restart=on-failure
RestartSec=5
UMask=0077
[Install]
WantedBy=default.target
UNIT
systemctl --user daemon-reload
echo 'Installed yunhai-guide@{assistant,voice,https,ar}.service'
