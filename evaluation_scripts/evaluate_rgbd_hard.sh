#!/bin/bash
set -e

BASE_DIR=${1:-"/media/shuo/T7/robolab/scripts/processed_clips/challanging_cases"}
MODEL_TYPE=${2:-"megasam"}
STRIDE=${3:-1}
CALIB_FILE="calib/kinect_crop.txt"
VENV="/home/shuo/ssd2/vision_task/neural_rendering/DROID-SLAM/.venv/bin/activate"

[ ! -d "$BASE_DIR" ] && { echo "Error: $BASE_DIR not found"; exit 1; }
[ ! -f "$CALIB_FILE" ] && { echo "Error: $CALIB_FILE not found"; exit 1; }

source $VENV
for scene_dir in "$BASE_DIR"/*/; do
    [ ! -d "$scene_dir" ] && continue

    scene_name=$(basename "$scene_dir")
    echo "Processing $scene_name with model=$MODEL_TYPE stride=$STRIDE"
    python demo_multicam_auto.py \
        --scene_dir "$scene_dir" \
        --calib "$CALIB_FILE" \
        --model_type "$MODEL_TYPE" \
        --stride "$STRIDE" \
        --filter_thresh 3.0 \
        --keyframe_thresh 8.0 \
# --save_type "${MODEL_TYPE}_s${STRIDE}" \
    echo "---"
done

echo "All scenes processed"
