#!/usr/bin/env bash
# Unified launcher.  ./zsd.sh {run|stop|build|validate|viz|anim|info|play|http} ...   (see ./zsd.sh --help)
# Default python = the SDK conda env (has unitree_sdk2py + cyclonedds).  Offline commands also work with
# ZSD_PYTHON=/usr/bin/python3 (viz/anim need matplotlib there).
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PY="${ZSD_PYTHON:-/home/unitree/miniconda3/envs/unitree_sdk2/bin/python}"
export PYTHONPATH="${ZSD_SDK_PATH:-/home/unitree/workwpace/unitree_ws/unitree_sdk2_python}:${PYTHONPATH:-}"
cd "$HERE"
exec "$PY" -m zsd.cli "$@"
