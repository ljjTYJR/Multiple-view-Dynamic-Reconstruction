#!/usr/bin/env python3
"""Multi-camera reconstruction: SLAM -> mono depth + flow -> optimization"""

import argparse
import subprocess
import sys
from pathlib import Path


def run_cmd(cmd, desc):
    print(f"\n{'='*80}\n{desc}\n{'='*80}\n{' '.join(cmd)}\n")
    ret = subprocess.run(cmd)
    if ret.returncode:
        sys.exit(f"Failed: {desc}")
    print(f"Done: {desc}")


def find_cameras(scene_dir):
    cams = []
    for d in sorted(Path(scene_dir).iterdir()):
        if d.is_dir() and not d.name.endswith('depth'):
            imgs = list(d.glob('*.jpg')) + list(d.glob('*.png'))
            if imgs:
                cams.append(d.name)
    return cams


def main():
    p = argparse.ArgumentParser(description='Multi-camera reconstruction pipeline')
    p.add_argument('--scene_dir', required=True, help='Scene dir with cam01/, cam02/, etc.')
    p.add_argument('--calib', required=True, help='Calibration file')

    # SLAM
    p.add_argument('--stride', type=int, default=1, help='Frame stride')
    p.add_argument('--model_type', default='megasam', choices=['megasam', 'droid'])
    p.add_argument('--filter_thresh', type=float, default=2.4)
    p.add_argument('--keyframe_thresh', type=float, default=4.0)
    p.add_argument('--prior_depth', action='store_true')

    # Depth
    p.add_argument('--depth_model_size', default='l', choices=['s', 'l'])
    p.add_argument('--depth_scale', type=float, default=1.0)
    p.add_argument('--depth_process_mode', type=str, default='depth', choices=['both', 'depth', 'preprocess'])

    # Flow
    p.add_argument('--flow_model', default='infinity1096/UFM-Base')
    p.add_argument('--flow_model_type', default='ufm', choices=['raft', 'ufm'])

    # Optimization
    p.add_argument('--output_suffix', default='ufm_opt_poses', help='Output suffix for optimization results')
    p.add_argument('--w_ratio', type=float, default=1.0)
    p.add_argument('--w_flow', type=float, default=0.2)
    p.add_argument('--w_si', type=float, default=0.1)
    p.add_argument('--w_grad', type=float, default=0.2)
    p.add_argument('--w_normal', type=float, default=1.0)

    # Skip flags
    p.add_argument('--skip_slam', action='store_true')
    p.add_argument('--skip_depth', action='store_true')
    p.add_argument('--skip_flow', action='store_true')
    p.add_argument('--skip_optimization', action='store_true')

    args = p.parse_args()

    # Validate
    scene = Path(args.scene_dir)
    if not scene.exists():
        sys.exit(f"Scene not found: {args.scene_dir}")
    if not Path(args.calib).exists():
        sys.exit(f"Calib not found: {args.calib}")

    cams = find_cameras(args.scene_dir)
    if not cams:
        sys.exit(f"No cameras found in {args.scene_dir}")

    # Determine pose method directory name
    pose_method = f"{args.model_type}_poses"
    output_method = f"{args.model_type}_{args.output_suffix}"

    print(f"\n{'='*80}\nMULTI-CAMERA RECONSTRUCTION\n{'='*80}")
    print(f"Scene:        {args.scene_dir}")
    print(f"Cameras:      {', '.join(cams)} ({len(cams)} total)")
    print(f"Pose method:  {pose_method}")
    print(f"Output:       {args.scene_dir}/{output_method}\n{'='*80}")

    # Step 1: Monocular depth (required for SLAM with prior_depth)
    if not args.skip_depth:
        cmd = ['python', 'preprocess_depth.py',
               '--input', args.scene_dir,
               '--stride', str(args.stride),
               '--model-size', args.depth_model_size,
               '--scale', str(args.depth_scale),
               '--mode', args.depth_process_mode]
        run_cmd(cmd, "Monocular depth")

    # Step 2: SLAM
    if not args.skip_slam:
        cmd = ['python', 'demo_multicam_auto.py',
               '--scene_dir', args.scene_dir,
               '--calib', args.calib,
               '--stride', str(args.stride),
               '--model_type', args.model_type,
               '--filter_thresh', str(args.filter_thresh),
               '--keyframe_thresh', str(args.keyframe_thresh)]
        if args.prior_depth:
            cmd.append('--prior_depth')
        run_cmd(cmd, "SLAM")

    # Step 3: Optical flow
    if not args.skip_flow:
        cmd = ['python', 'cvd_opt/preprocess_flow_multi.py',
               '--model', args.flow_model,
               '--model_type', args.flow_model_type,
               '--scene_name', args.scene_dir]
        run_cmd(cmd, "Optical flow")

    # Step 4: Optimization
    if not args.skip_optimization:
        img_ext = 'png' if list((scene / cams[0]).glob('*.png')) else 'jpg'
        cmd = ['python', 'cvd_opt/cvd_opt_multi_cam.py',
               '--scene_dir', args.scene_dir,
               '--pose_method', pose_method,
               '--output_suffix', args.output_suffix,
               '--num_cams', str(len(cams)),
               '--image_ext', img_ext,
               '--w_ratio', str(args.w_ratio),
               '--w_flow', str(args.w_flow),
               '--w_si', str(args.w_si),
               '--w_grad', str(args.w_grad),
               '--w_normal', str(args.w_normal)]
        run_cmd(cmd, "Depth optimization")

    # Summary
    print(f"\n{'='*80}\nCOMPLETED\n{'='*80}")
    if not args.skip_depth:
        print(f"\nMono depth:   {args.scene_dir}/<cam>_uni_depth/")
    if not args.skip_slam:
        print(f"SLAM outputs: {args.scene_dir}/{pose_method}/")
    if not args.skip_flow:
        print(f"Optical flow: {args.scene_dir}/")
    if not args.skip_optimization:
        print(f"Final depth:  {args.scene_dir}/{output_method}/<cam>_depth/")
        print(f"Final poses:  {args.scene_dir}/{output_method}/<cam>_poses.txt")
    print(f"{'='*80}\n")


if __name__ == '__main__':
    main()
