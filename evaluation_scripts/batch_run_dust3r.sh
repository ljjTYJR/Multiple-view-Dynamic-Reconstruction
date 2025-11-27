#!/bin/bash
set -e

BASE_DIR=${1:-"/media/shuo/T7/robolab/scripts/processed_clips/11_08"}
VENV="/home/shuo/ssd2/vision_task/neural_rendering/DROID-SLAM/.venv/bin/activate"

[ ! -d "$BASE_DIR" ] && { echo "Error: $BASE_DIR not found"; exit 1; }

source $VENV
for scene_dir in "$BASE_DIR"/*/; do
    [ ! -d "$scene_dir" ] && continue

    scene_name=$(basename "$scene_dir")
    echo "Processing $scene_name with dust3r optimization"
    python cvd_opt/dust3r_opt_multicam.py \
        --scene_path "$scene_dir"

    echo "Results saved in: $scene_dir"
    echo "---"
done

echo "All scenes processed"
