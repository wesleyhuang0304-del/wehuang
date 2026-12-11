#!/usr/bin/env bash
# Idempotent environment setup for the shared film render toolchain
# (Middle-earth short and Xiangya marathon promo).
set -euo pipefail

cd "$(dirname "$0")/.."

export DEBIAN_FRONTEND=noninteractive
sudo apt-get update
sudo apt-get install -y --no-install-recommends \
  ffmpeg \
  fluidsynth \
  fluid-soundfont-gm \
  sox \
  libegl1 \
  libgl1 \
  libgl1-mesa-dri

PIP_FLAGS=(--no-input)
if python3 -m pip install --help 2>/dev/null | grep -q -- '--break-system-packages'; then
  PIP_FLAGS+=(--break-system-packages)
fi
python3 -m pip install "${PIP_FLAGS[@]}" -r requirements.txt
