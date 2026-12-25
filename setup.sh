#!/usr/bin/env bash
# Creates the environment, fetches the Depth Anything V2 code, and downloads the Small outdoor weights.
set -euo pipefail
cd "$(dirname "$0")"

DA_COMMIT=a561b849ebae10a6f5ef49e26c83cbbcd36c71bf
WEIGHTS=depth_anything_v2_metric_vkitti_vits.pth

[ -d venv ] || python3.11 -m venv venv
venv/bin/python -m pip install -r requirements.txt

[ -d Depth-Anything-V2 ] || git clone https://github.com/DepthAnything/Depth-Anything-V2
git -C Depth-Anything-V2 checkout -q "$DA_COMMIT"

mkdir -p Depth-Anything-V2/checkpoints
if [ ! -f "Depth-Anything-V2/checkpoints/$WEIGHTS" ]; then
  curl -L --fail -o "Depth-Anything-V2/checkpoints/$WEIGHTS.part" \
    "https://huggingface.co/depth-anything/Depth-Anything-V2-Metric-VKITTI-Small/resolve/main/$WEIGHTS?download=true"
  mv "Depth-Anything-V2/checkpoints/$WEIGHTS.part" "Depth-Anything-V2/checkpoints/$WEIGHTS"
fi
echo "Done. Activate the environment with: source venv/bin/activate"
