#!/bin/bash
set -e

BASE_DIR=${1:-"/media/shuo/T7/multiple_views/MultiCamVideo-Dataset/processed_videos"}
CALIB_FILE="calib/multi_cam_crop.txt"

[ ! -d "$BASE_DIR" ] && { echo "Error: $BASE_DIR not found"; exit 1; }
[ ! -f "$CALIB_FILE" ] && { echo "Error: $CALIB_FILE not found"; exit 1; }

for scene_dir in "$BASE_DIR"/*/; do
    [ ! -d "$scene_dir" ] && continue

    scene_name=$(basename "$scene_dir")
    echo "Processing $scene_name with model=megasam stride=1"
    source /home/shuo/ssd2/vision_task/neural_rendering/DROID-SLAM/.venv/bin/activate
    python demo_multicam_auto.py \
        --scene_dir "$scene_dir" \
        --calib "$CALIB_FILE" \
        --model_type megasam \
        --stride 1 \
        --filter_thresh 0.0 \
        --keyframe_thresh 0.0 \

    echo "Results: ${scene_dir}megasam_poses/"
    echo "---"
done

echo "All scenes processed"
