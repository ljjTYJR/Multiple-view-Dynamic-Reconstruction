import sys
sys.path.append('droid_slam')

import argparse
import cv2
import numpy as np
import torch
import yaml
from pathlib import Path
from tqdm import tqdm
from lietorch import SE3
from droid import Droid
from droid_async import DroidAsync


def discover_cameras(scene_dir):
    """Auto-discover camera subdirectories containing images and depth."""
    scene_path = Path(scene_dir)
    cameras = []

    for subdir in sorted(scene_path.iterdir()):
        if not subdir.is_dir() or subdir.name.endswith('depth'):
            continue
        images = list(subdir.glob('*.jpg')) + list(subdir.glob('*.png')) + list(subdir.glob('*.jpeg'))
        if images:
            # Check for corresponding depth directory
            depth_dir = scene_path / f"{subdir.name}_uni_depth" / "unidepth"
            depth_path = str(depth_dir) if depth_dir.exists() else None
            cameras.append((subdir.name, str(subdir), depth_path))
            print(f"Found {subdir.name}: {len(images)} images" +
                  (f" (depth: {depth_dir.parent.name})" if depth_path else ""))

    return cameras


def load_calibration(calib_path):
    """Load calibration and return intrinsics tuple and K matrix."""
    calib = np.loadtxt(calib_path, delimiter=" ")
    fx, fy, cx, cy = calib[:4]
    K = np.eye(3)
    K[0, 0], K[0, 2] = fx, cx
    K[1, 1], K[1, 2] = fy, cy
    return calib, (fx, fy, cx, cy), K


def process_image(img_path, calib, K, intrinsics, depth_path=None):
    """Load, undistort, resize, and tensorize a single image with optional depth."""
    img = cv2.imread(img_path)
    if img is None:
        return None, None, None

    # Undistort if distortion coefficients present
    if len(calib) > 4:
        img = cv2.undistort(img, K, calib[4:])

    # Resize to target resolution while maintaining aspect ratio
    h0, w0 = img.shape[:2]
    scale = np.sqrt((384 * 512) / (h0 * w0))
    h1, w1 = int(h0 * scale), int(w0 * scale)
    img = cv2.resize(img, (w1, h1))
    img = img[:h1 - h1 % 8, :w1 - w1 % 8]

    # Convert to tensor
    img_tensor = torch.as_tensor(img).permute(2, 0, 1)[None]

    # Scale intrinsics
    fx, fy, cx, cy = intrinsics
    intrinsics_scaled = torch.as_tensor([fx * w1 / w0, fy * h1 / h0, cx * w1 / w0, cy * h1 / h0])

    # Load and resize depth if available
    depth_tensor = None
    if depth_path is not None and Path(depth_path).exists():
        depth_data = np.load(depth_path)
        depth = depth_data['depth']
        depth_resized = cv2.resize(depth, (w1, h1), interpolation=cv2.INTER_LINEAR)
        depth_resized = depth_resized[:h1 - h1 % 8, :w1 - w1 % 8]
        depth_tensor = torch.as_tensor(depth_resized, dtype=torch.float32)

    return img_tensor, intrinsics_scaled, depth_tensor


def multi_camera_stream(imagedir_list, calib_list, depth_dir_list, stride, use_prior_depth=False):
    """Generate synchronized frames from multiple cameras with optional depth."""
    # Load all calibrations
    calibs = [load_calibration(c) for c in calib_list]

    # Get image lists for all cameras
    image_lists = [sorted(Path(d).iterdir())[::stride] for d in imagedir_list]
    n_frames = min(len(lst) for lst in image_lists)

    for t in range(n_frames):
        images, intrinsics, depths = [], [], [] if use_prior_depth else None

        for img_list, (calib, intr, K), depth_dir in zip(image_lists, calibs, depth_dir_list):
            img_path = img_list[t]
            depth_path = None
            # Only load depth if use_prior_depth is True and depth_dir is not None
            if use_prior_depth and depth_dir is not None:
                depth_path = Path(depth_dir) / f"{img_path.stem}.npz"

            img_tensor, intr_scaled, depth_tensor = process_image(str(img_path), calib, K, intr, depth_path)
            if img_tensor is not None:
                images.append(img_tensor)
                intrinsics.append(intr_scaled)
                # Only append depth if using prior depth
                if use_prior_depth:
                    depths.append(depth_tensor if depth_dir is not None else None)

        if images:
            yield t, images, intrinsics, depths

def write_tum_pose(f, timestamp, c2w, prefix=""):
    """Write a single pose in TUM format."""
    t = c2w[0:3]
    q = c2w[3:]
    f.write(f"{prefix}{timestamp} {t[0]:.6f} {t[1]:.6f} {t[2]:.6f} "
            f"{q[0]:.6f} {q[1]:.6f} {q[2]:.6f} {q[3]:.6f}\n")


def save_trajectories_tum(scene_dir, camera_names, droid, save_type="megasam", stride=1):
    """Save trajectories in TUM format: timestamp tx ty tz qx qy qz qw."""
    scene_path = Path(scene_dir) / f"{save_type}_poses"
    scene_path.mkdir(parents=True, exist_ok=True)
    n_cameras = getattr(droid.video, 'camera_num', 1)
    buffer_size = getattr(droid.video, 'buffer_size', droid.video.counter.value)
    n_frames = droid.video.counter.value

    print(f"\nSaving {n_cameras} cameras, {n_frames} frames each")

    # Save per-camera trajectories
    for cam_idx in range(n_cameras):
        offset = cam_idx * buffer_size
        w2c_poses = SE3(droid.video.poses[offset:offset + n_frames])
        c2w_poses = w2c_poses.inv().data.cpu().numpy()

        cam_name = camera_names[cam_idx] if cam_idx < len(camera_names) else f"camera_{cam_idx}"
        tum_file = scene_path / f"{cam_name}_poses.txt"

        with open(tum_file, 'w') as f:
            f.write("# TUM format: timestamp tx ty tz qx qy qz qw\n")
            for i, c2w in enumerate(c2w_poses):
                write_tum_pose(f, i * stride, c2w)

        print(f"  {cam_name}: {tum_file}")

    # TODO: Save combined trajectory

def save_traj_from_result(scene_dir, camera_names, droid, results, pairs, save_type="megasam", stride=1, prior_depth=False):
    """Save trajectories in TUM format: timestamp tx ty tz qx qy qz qw."""
    scene_path = Path(scene_dir) / f"{save_type}_poses"
    scene_path.mkdir(parents=True, exist_ok=True)
    n_cameras = getattr(droid.video, 'camera_num', 1)
    # get mono_depth
    # Save per-camera trajectories
    for cam_idx in range(n_cameras):
        c2w_poses = results[f'camera_{cam_idx}']['poses']
        cam_name = camera_names[cam_idx] if cam_idx < len(camera_names) else f"camera_{cam_idx}"
        tum_file = scene_path / f"{cam_name}_poses.txt"
        with open(tum_file, 'w') as f:
            f.write("# TUM format: timestamp tx ty tz qx qy qz qw\n")
            for i, c2w in enumerate(c2w_poses):
                write_tum_pose(f, i * stride, c2w)

        print(f"  {cam_name}: {tum_file}")

    if prior_depth:
        # save scaled prior depths
        print("\nSaving monocular depths...")
        buffer_size = getattr(droid.video, 'buffer_size', droid.video.buffer_size)
        n_frames = int(droid.video.counter.value / n_cameras)

        for cam_idx in range(n_cameras):
            offset = cam_idx * buffer_size
            cam_name = camera_names[cam_idx] if cam_idx < len(camera_names) else f"camera_{cam_idx}"
            depth_dir = scene_path / f"{cam_name}_mono_depth"
            depth_dir.mkdir(parents=True, exist_ok=True)

            # Extract monocular depths for this camera
            mono_depths = droid.video.depths_mono_full[offset:offset + n_frames]

            for i in range(n_frames):
                depth_file = depth_dir / f"{i * stride:05d}_depth.npy"
                depth_array = mono_depths[i].cpu().numpy()
                np.save(depth_file, depth_array)

            print(f"  {cam_name}: saved {n_frames} depth maps to {depth_dir}")

    # save the pairs information as npz file
    pairs_file = scene_path / "pairs.npz"
    np.savez_compressed(pairs_file, **pairs)
    print(f"  Saved pairs information to: {pairs_file}")

def save_args_to_yaml(scene_dir, args, camera_names, model_type="megasam"):
    """Save experiment arguments to YAML file for reproducibility."""
    scene_path = Path(scene_dir) / f"{model_type}_poses"
    scene_path.mkdir(parents=True, exist_ok=True)
    yaml_file = scene_path / "run_config.yaml"

    # Convert args to dictionary and make it serializable
    args_dict = vars(args).copy()

    # Convert Path objects to strings
    for key, value in args_dict.items():
        if isinstance(value, Path):
            args_dict[key] = str(value)

    # Add camera information
    args_dict['camera_names'] = camera_names
    args_dict['n_cameras'] = len(camera_names)

    with open(yaml_file, 'w') as f:
        yaml.dump(args_dict, f, default_flow_style=False, sort_keys=False)

    print(f"\nSaved configuration to: {yaml_file}")


def parse_args():
    """Parse command line arguments."""
    p = argparse.ArgumentParser()
    p.add_argument("--scene_dir", required=True, help="scene directory with camera subdirectories")
    p.add_argument("--calib", required=True, help="calibration file (applied to all cameras)")
    p.add_argument("--t0", type=int, default=0, help="starting frame")
    p.add_argument("--stride", type=int, default=1, help="frame stride")
    p.add_argument("--model_type", default="megasam", choices=["megasam", "droid"], help="model type")
    p.add_argument("--buffer", type=int, default=256, help="video buffer size")

    # SLAM parameters
    p.add_argument("--beta", type=float, default=0.3, help="flow translation/rotation weight")
    p.add_argument("--filter_thresh", type=float, default=2.4, help="motion threshold for keyframe")
    p.add_argument("--warmup", type=int, default=8, help="warmup frames")
    p.add_argument("--keyframe_thresh", type=float, default=4.0, help="keyframe creation threshold")
    p.add_argument("--frontend_thresh", type=float, default=16.0, help="frontend edge distance")
    p.add_argument("--frontend_window", type=int, default=25, help="frontend optimization window")
    p.add_argument("--frontend_radius", type=int, default=2, help="frontend edge radius")
    p.add_argument("--frontend_nms", type=int, default=1, help="frontend edge NMS")
    p.add_argument("--backend_thresh", type=float, default=22.0, help="backend threshold")
    p.add_argument("--backend_radius", type=int, default=2, help="backend radius")
    p.add_argument("--backend_nms", type=int, default=3, help="backend NMS")
    p.add_argument("--prior_depth", action="store_true", default=False, help="use prior depth if available")

    # Execution options
    p.add_argument("--upsample", action="store_true", help="upsample depth maps")
    p.add_argument("--asynchronous", action="store_true", help="async frontend/backend")
    p.add_argument("--frontend_device", default="cuda", help="frontend device")
    p.add_argument("--backend_device", default="cuda", help="backend device")
    p.add_argument("--rr_vis", action="store_true", help="enable rerun visualization")

    # save options
    p.add_argument("--save_type", default=None, help="type of saving method (defaults to model_type if not set)")

    return p.parse_args()


def main():
    """Main entry point."""
    args = parse_args()

    # Set model weights
    weights_map = {"megasam": "weights/megasam_final.pth", "droid": "weights/droid.pth"}
    args.weights = weights_map[args.model_type]
    args.stereo = False

    # Set save_type to model_type if not explicitly provided
    if args.save_type is None:
        args.save_type = args.model_type

    torch.multiprocessing.set_start_method('spawn')

    # Discover cameras
    cameras = discover_cameras(args.scene_dir)
    if not cameras:
        raise ValueError(f"No camera directories found in {args.scene_dir}")

    print(f"\nProcessing {len(cameras)} cameras")
    camera_names = [name for name, _, _ in cameras]
    camera_dirs = [path for _, path, _ in cameras]
    depth_dirs = [depth for _, _, depth in cameras]
    calib_list = [args.calib] * len(cameras)

    # Process frames
    droid = None
    stream = multi_camera_stream(camera_dirs, calib_list, depth_dirs, args.stride, args.prior_depth)

    for t, images, intrinsics, depths in tqdm(stream, desc="Tracking"):
        if t < args.t0:
            continue

        if droid is None:
            args.image_size = [images[0].shape[2], images[0].shape[3]]
            args.n_cameras = len(cameras)
            droid = DroidAsync(args) if args.asynchronous else Droid(args)

        droid.track_multi(t, images, intrinsics, depths)

    if args.filter_thresh == 0:
        # all frames
        # save_trajectories_tum(args.scene_dir, camera_names, droid, args.save_type, args.stride)
        results, pairs = droid.terminate_multi(multi_camera_stream(camera_dirs, calib_list, depth_dirs, args.stride))
        save_traj_from_result(args.scene_dir, camera_names, droid, results, pairs, args.save_type, args.stride, args.prior_depth)
    else:
        # interpolation
        results, pairs = droid.terminate_multi(multi_camera_stream(camera_dirs, calib_list, depth_dirs, args.stride))
        save_traj_from_result(args.scene_dir, camera_names, droid, results, pairs, args.save_type, args.stride, args.prior_depth)
    # Save configuration
    save_args_to_yaml(args.scene_dir, args, camera_names, args.save_type)

    print("\nDone!")


if __name__ == '__main__':
    main()
