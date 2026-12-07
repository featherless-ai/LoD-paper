#!/usr/bin/env bash
set -euo pipefail

revision=8e0db4fa562d727ea28b8d63015c196db7d97cae
destination="${VIDEO_LOD_SOL_SOURCE:-$HOME/work/sol-engine-reference}"

if [[ ! -d "$destination/.git" ]]; then
  git clone --filter=blob:none --branch sol-engine \
    https://github.com/NVlabs/Sana.git "$destination"
fi
git -C "$destination" fetch origin "$revision"
git -C "$destination" checkout --detach "$revision"
git -C "$destination" rev-parse HEAD
