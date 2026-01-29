# Copyright 2025 DeepMind Technologies Limited
# Licensed under the Apache License, Version 2.0

"""Consistent video depth optimization for multiple cameras with optical flow."""

import argparse
import os
from glob import glob
from pathlib import Path

import cv2
import kornia
import numpy as np
import torch
from lietorch import SE3
from scipy.spatial.transform import Rotation

from geometry_utils import NormalGenerator

# Optimization constants
ALPHA_MOTION = 0.25
RESIZE_FACTOR = 0.5
DEPTH_MIN = 1e-3
DEPTH_MAX = 1e3


def gradient_loss(gt, pred, u):
    """
    Compute gradient consistency loss between predicted and ground truth depth.

    Args:
        gt: Ground truth depth (log space)
        pred: Predicted depth (log space)
        u: Uncertainty (unused, kept for API compatibility)

    Returns:
        Weighted gradient consistency loss
    """
    del u
    diff = pred - gt

    v_grad = torch.abs(diff[..., :-2, 1:-1] - diff[..., 2:, 1:-1])
    h_grad = torch.abs(diff[..., 1:-1, :-2] - diff[..., 1:-1, 2:])

    pred_grad = (torch.abs(pred[..., :-2, 1:-1] - pred[..., 2:, 1:-1]) +
                 torch.abs(pred[..., 1:-1, :-2] - pred[..., 1:-1, 2:]))
    gt_grad = (torch.abs(gt[..., :-2, 1:-1] - gt[..., 2:, 1:-1]) +
               torch.abs(gt[..., 1:-1, :-2] - gt[..., 1:-1, 2:]))

    grad_diff = torch.abs(pred_grad - gt_grad)
    nearby_mask = (torch.exp(gt[..., 1:-1, 1:-1]) > 1.0).float().detach()
    weight = (1.0 - torch.exp(-grad_diff * 5.0)).detach() * nearby_mask

    return torch.mean(h_grad * weight) + torch.mean(v_grad * weight)


def si_loss(gt, pred):
    """
    Scale-invariant loss for depth estimation.

    Args:
        gt: Ground truth disparity [N, H, W]
        pred: Predicted disparity [N, H, W]

    Returns:
        Scale-invariant loss value
    """
    log_gt = torch.log(torch.clamp(gt, DEPTH_MIN, DEPTH_MAX)).view(gt.shape[0], -1)
    log_pred = torch.log(torch.clamp(pred, DEPTH_MIN, DEPTH_MAX)).view(pred.shape[0], -1)
    log_diff = log_gt - log_pred
    num_pixels = gt.shape[-2] * gt.shape[-1]

    loss = (torch.sum(log_diff ** 2, dim=-1) / num_pixels -
            torch.sum(log_diff, dim=-1) ** 2 / (num_pixels ** 2))
    return torch.mean(loss)


def compute_foreground_mask(disp, mode="sobel", beta=10.0):
    """Compute foreground mask based on depth edge detection."""
    grad = kornia.filters.spatial_gradient(disp, mode=mode, normalized=False)
    grad_mag = torch.sqrt(grad[:, :, 0] ** 2 + grad[:, :, 1] ** 2)
    alpha = torch.exp(-beta * grad_mag).detach()
    return alpha


def create_pixel_grid(H, W, device):
    """Create normalized pixel coordinate grid [1, H, W, 2]."""
    yy, xx = torch.meshgrid(torch.arange(H), torch.arange(W), indexing='ij')
    grid = torch.stack([xx, yy], dim=-1).float().to(device)
    return grid.unsqueeze(0)


def consistency_loss_multi_cam(
    cam_c2w,
    K_list,
    K_inv_list,
    disp_data,
    init_disp,
    uncertainty,
    flows,
    flow_masks,
    ii,
    jj,
    cam_ii,
    cam_jj,
    compute_normals,
    fg_alpha,
    num_cams,
    frames_per_cam,
    w_ratio=1.0,
    w_flow=0.2,
    w_si=1.0,
    w_grad=2.0,
    w_normal=4.0,
):
    """
    Multi-camera consistency loss for video depth optimization.

    Handles both temporal flows (within camera) and cross-view flows (between cameras).

    Args:
        cam_c2w: Camera-to-world matrices [total_frames, 4, 4]
        K_list: List of intrinsic matrices [num_cams] each [3, 3]
        K_inv_list: List of inverse intrinsic matrices [num_cams] each [3, 3]
        disp_data: Current disparity estimates [total_frames, H, W]
        init_disp: Initial disparity from monocular depth [total_frames, H, W]
        uncertainty: Per-pixel uncertainty [total_frames, 1, H, W]
        flows: Optical flow between frame pairs [M, 2, H, W]
        flow_masks: Valid flow masks [M, 1, H, W]
        ii: Source frame indices [M]
        jj: Target frame indices [M]
        cam_ii: Source camera indices [M]
        cam_jj: Target camera indices [M]
        compute_normals: Normal computation module
        fg_alpha: Foreground mask [total_frames, H, W]
        num_cams: Number of cameras
        frames_per_cam: List of frame counts per camera
        w_ratio: Weight for depth ratio loss
        w_flow: Weight for flow loss
        w_si: Weight for scale-invariant loss
        w_grad: Weight for gradient loss
        w_normal: Weight for normal loss

    Returns:
        Weighted total loss
    """
    _, H, W = disp_data.shape
    grid = create_pixel_grid(H, W, disp_data.device)

    # Prepare flow data
    flows_hw = flows.permute(0, 2, 3, 1)
    flow_masks_hw = flow_masks.permute(0, 2, 3, 1).squeeze(-1)

    # Get camera transforms for source and target frames
    # Convert local frame indices to global frame indices
    cam_offsets_tensor = torch.tensor(
        [0] + list(np.cumsum(frames_per_cam[:-1])), device=ii.device, dtype=torch.long
    )
    ii_global = ii + cam_offsets_tensor[cam_ii]
    jj_global = jj + cam_offsets_tensor[cam_jj]

    # Select poses using global indices
    cam_i = torch.index_select(cam_c2w, dim=0, index=ii_global)
    cam_j = torch.index_select(cam_c2w, dim=0, index=jj_global)
    cam_i2j = torch.bmm(torch.linalg.inv(cam_j), cam_i)


    K_i_list = []
    K_inv_i_list = []
    for flow_idx in range(len(ii)):
        cam_idx_i = cam_ii[flow_idx].item()
        K_i_list.append(K_list[cam_idx_i])
        K_inv_i_list.append(K_inv_list[cam_idx_i])

    K_i = torch.stack(K_i_list, dim=0)  # [M, 3, 3]
    K_inv_i = torch.stack(K_inv_i_list, dim=0)  # [M, 3, 3]

    # Sample disparity from target frame j using optical flow
    pixel_locs = grid + flows_hw
    resize_factor = torch.tensor([W - 1.0, H - 1.0], device=grid.device)[None, None, None]
    normalized_locs = 2 * (pixel_locs / resize_factor) - 1.0

    disp_j = torch.index_select(disp_data, dim=0, index=jj_global)[:, None]
    disp_sampled = torch.nn.functional.grid_sample(disp_j, normalized_locs, align_corners=True)

    uncertainty_i = torch.index_select(uncertainty, dim=0, index=ii_global).squeeze(1)

    # Backproject pixels from frame i to 3D
    grid_homo = torch.cat([grid, torch.ones_like(grid[..., :1])], dim=-1).unsqueeze(-1)
    disp_i = torch.index_select(disp_data, dim=0, index=ii_global)
    depth_i = 1.0 / torch.clamp(disp_i, DEPTH_MIN, DEPTH_MAX)
    pts_3d_i = depth_i[..., None, None] * (K_inv_i[:, None, None] @ grid_homo)

    # Transform 3D points from frame i to frame j
    R = cam_i2j[:, None, None, :3, :3]
    t = cam_i2j[:, None, None, :3, 3:4]
    pts_3d_j = (R @ pts_3d_i) + t
    depth_j_reproj = pts_3d_j[:, :, :, 2:3, 0]
    disp_j_reproj = 1.0 / torch.clamp(depth_j_reproj, 0.1, DEPTH_MAX)

    # Project 3D points to 2D in frame j
    pts_2d_j = K_i[:, None, None] @ pts_3d_j
    valid_depth = pts_2d_j[:, :, :, 2, 0] > 0.1
    flow_masks_valid = flow_masks_hw * valid_depth
    pts_2d_j = pts_2d_j[:, :, :, :2, 0] / torch.clamp(pts_2d_j[:, :, :, 2:, 0], DEPTH_MIN, DEPTH_MAX)

    disp_sampled = torch.clamp(disp_sampled, DEPTH_MIN, 1e2)
    disp_j_reproj = torch.clamp(disp_j_reproj, DEPTH_MIN, 1e2)

    # Depth consistency loss
    ratio = torch.maximum(disp_sampled.squeeze() / disp_j_reproj.squeeze(),
                         disp_j_reproj.squeeze() / disp_sampled.squeeze())
    ratio_error = torch.abs(ratio - 1.0)

    loss_d_ratio = torch.sum(
        (ratio_error * uncertainty_i + ALPHA_MOTION * torch.log(1.0 / uncertainty_i)) * flow_masks_valid
    ) / (torch.sum(flow_masks_valid) + 1e-8)

    # Flow reprojection loss
    flow_error = torch.abs(pts_2d_j - pixel_locs)
    loss_flow = torch.sum(
        (flow_error * uncertainty_i[..., None] + ALPHA_MOTION * torch.log(1.0 / uncertainty_i[..., None]))
        * flow_masks_valid[..., None]
    ) / (torch.sum(flow_masks_valid) * 2.0 + 1e-8)

    # Scale-invariant prior loss
    loss_prior = si_loss(init_disp, disp_data)

    # Normal consistency loss
    pred_depth = 1.0 / torch.clamp(disp_data[:, None], DEPTH_MIN, DEPTH_MAX)
    init_depth = 1.0 / torch.clamp(init_disp[:, None], DEPTH_MIN, DEPTH_MAX)
    pred_normal = compute_normals[0](pred_depth, K_inv_list[0][None])
    init_normal = compute_normals[0](init_depth, K_inv_list[0][None])
    loss_normal = torch.mean(fg_alpha * (1.0 - torch.sum(pred_normal * init_normal, dim=1)))

    # Multi-scale gradient loss
    loss_grad = 0.0
    for scale in range(4):
        scale_factor = 1.0 / (2 ** scale)
        disp_pred_scaled = torch.nn.functional.interpolate(
            disp_data[:, None], scale_factor=scale_factor, mode="nearest-exact"
        )
        disp_init_scaled = torch.nn.functional.interpolate(
            init_disp[:, None], scale_factor=scale_factor, mode="nearest-exact"
        )
        uncertainty_scaled = torch.nn.functional.interpolate(
            uncertainty, scale_factor=scale_factor, mode="nearest-exact"
        )
        loss_grad += gradient_loss(torch.log(disp_pred_scaled), torch.log(disp_init_scaled), uncertainty_scaled)

    return (w_ratio * loss_d_ratio +
            w_flow * loss_flow +
            w_si * loss_prior +
            w_normal * loss_normal +
            w_grad * loss_grad)


def load_tum_poses(pose_file):
    """Load camera poses from TUM format file."""
    pose_data = np.loadtxt(pose_file, skiprows=1)
    translations = pose_data[:, 1:4]
    quaternions = pose_data[:, 4:8]

    se3_data = np.concatenate([translations, quaternions], axis=1)
    poses_se3 = SE3(torch.from_numpy(se3_data).float())
    poses = poses_se3.matrix().cpu().numpy()

    return poses


def load_images(image_dir, extension="png"):
    """Load images from directory."""
    img_pattern = os.path.join(image_dir, f"*.{extension}")
    img_paths = sorted(glob(img_pattern))

    if not img_paths:
        raise ValueError(f"No {extension} images found in {image_dir}")

    images = []
    for img_path in img_paths:
        img = cv2.imread(img_path)
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        images.append(img)

    images = np.array(images).transpose(0, 3, 1, 2)
    return images


def load_depth_maps(depth_dir):
    """Load depth maps from directory."""
    depth_files = sorted(glob(os.path.join(depth_dir, "*_depth.npy")))

    if not depth_files:
        raise ValueError(f"No depth files found in {depth_dir}")

    depths = []
    for depth_file in depth_files:
        depth = np.load(depth_file)
        depths.append(depth)

    depths = np.array(depths)
    return depths


def load_optical_flow_multi_cam(flow_dir):
    """
    Load multi-camera optical flow data.

    Returns:
        Tuple of (flows, flow_masks, frame_pairs, cam_pairs)
    """
    flows = np.load(os.path.join(flow_dir, "flows.npy"), allow_pickle=True)
    flow_masks = np.load(os.path.join(flow_dir, "flows_masks.npy"), allow_pickle=True).astype(np.float32)
    frame_pairs = np.load(os.path.join(flow_dir, "ii-jj.npy"), allow_pickle=True)
    cam_pairs = np.load(os.path.join(flow_dir, "cam_ii-jj.npy"), allow_pickle=True)

    return flows, flow_masks, frame_pairs, cam_pairs


def load_intrinsics(intrinsics_file):
    """Load camera intrinsics from file."""
    intrinsics = np.loadtxt(intrinsics_file)

    if intrinsics.shape != (4,):
        raise ValueError(f"Intrinsics file must contain exactly 4 values (fx fy cx cy), got shape {intrinsics.shape}")

    return intrinsics


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description='Multi-camera consistent video depth optimization')

    # Input paths
    parser.add_argument("--scene_dir", type=str, required=True,
                        help="Scene directory containing cam01, cam02, etc. subdirectories and flow files")
    parser.add_argument("--flow_dir", type=str, required=False, default=None,
                        help="Directory containing multi-camera optical flow (default: same as scene_dir)")
    parser.add_argument("--pose_method", type=str, required=True,
                        help="Pose method name (e.g., 'megasam_poses', 'droid_poses') - used for input and output paths")
    parser.add_argument("--output_suffix", type=str, default="ufm_opt",
                        help="Output suffix for optimized results (default: ufm_opt)")

    # Camera setup
    parser.add_argument("--num_cams", type=int, required=True,
                        help="Number of cameras")
    parser.add_argument("--image_ext", type=str, default="png", choices=["png", "jpg"],
                        help="Image file extension (default: png)")

    # Loss weights
    parser.add_argument("--w_ratio", type=float, default=1.0,
                        help="Depth ratio consistency loss weight (default: 1.0)")
    parser.add_argument("--w_flow", type=float, default=0.2,
                        help="Flow reprojection loss weight (default: 0.2)")
    parser.add_argument("--w_si", type=float, default=0.1,
                        help="Scale-invariant prior loss weight (default: 1.0)")
    parser.add_argument("--w_grad", type=float, default=0.2,
                        help="Gradient consistency loss weight (default: 2.0)")
    parser.add_argument("--w_normal", type=float, default=1.0,
                        help="Normal consistency loss weight (default: 6.0)")

    args = parser.parse_args()

    # Default flow_dir to scene_dir if not specified
    if args.flow_dir is None:
        args.flow_dir = args.scene_dir
        print(f"Flow directory not specified, using scene directory: {args.flow_dir}")

    # Construct output directory name from pose_method and output_suffix
    # e.g., "megasam_poses" + "ufm_opt" -> "megasam_ufm_opt"
    method_base = args.pose_method.replace('_poses', '')  # Remove '_poses' suffix if present
    output_dir_name = f"{method_base}_{args.output_suffix}"
    output_dir = os.path.join(args.scene_dir, output_dir_name)

    print("=" * 80)
    print("CVD Multi-Camera Optimization")
    print("=" * 80)
    print(f"  Scene dir:   {args.scene_dir}")
    print(f"  Flow dir:    {args.flow_dir}")
    print(f"  Pose method: {args.pose_method}")
    print(f"  Output dir:  {output_dir}")
    print(f"  Num cameras: {args.num_cams}")
    print(f"  Loss weights: ratio={args.w_ratio}, flow={args.w_flow}, si={args.w_si}, "
          f"grad={args.w_grad}, normal={args.w_normal}")
    print("=" * 80)

    # Load data for all cameras
    print("\nLoading data...")
    all_images = []
    all_depths = []
    all_poses = []
    all_intrinsics = []
    all_original_frame_nums = []  # Track frame indices from pose file
    frames_per_cam = []

    for cam_idx in range(args.num_cams):
        cam_name = f"cam{cam_idx+1:02d}"
        print(f"\n  Camera {cam_idx} ({cam_name}):")

        # Paths
        img_dir = os.path.join(args.scene_dir, cam_name)
        depth_dir = os.path.join(args.scene_dir, args.pose_method, f"{cam_name}_mono_depth")
        pose_file = os.path.join(args.scene_dir, args.pose_method, f"{cam_name}_poses.txt")
        intrinsics_file = os.path.join(args.scene_dir, "intrinsics", f"{cam_name}_intrinsics.txt")

        # Read frame indices from pose file (first column = timestamp/frame_idx)
        pose_data = np.loadtxt(pose_file, skiprows=1)
        frame_indices = pose_data[:, 0].astype(int)  # Extract frame indices from timestamp column
        print(f"    Pose file has {len(frame_indices)} frames with indices: {frame_indices[:5].tolist()}...")

        # Load full datasets
        all_images_full = load_images(img_dir, args.image_ext)
        all_depths_full = load_depth_maps(depth_dir)
        intrinsics = load_intrinsics(intrinsics_file)

        # Select only frames specified in pose file
        images = all_images_full[frame_indices]
        depths = all_depths_full
        poses = load_tum_poses(pose_file)  # Already has correct number of poses

        print(f"    Selected {len(images)} frames from {len(all_images_full)} total frames")
        print(f"    Images:      {images.shape}")
        print(f"    Depths:      {depths.shape}")
        print(f"    Poses:       {poses.shape}")
        print(f"    Intrinsics:  fx={intrinsics[0]:.2f}, fy={intrinsics[1]:.2f}")

        all_images.append(images)
        all_depths.append(depths)
        all_poses.append(poses)
        all_intrinsics.append(intrinsics)
        all_original_frame_nums.append(frame_indices.tolist())
        frames_per_cam.append(len(images))

    # Load multi-camera optical flow
    flows, flow_masks, frame_pairs, cam_pairs = load_optical_flow_multi_cam(args.flow_dir)
    print(f"\n  Flows before filtering: {flows.shape} (M, 2, H, W)")
    print(f"  Frame pairs: {frame_pairs.shape} (2, M)")
    print(f"  Camera pairs: {cam_pairs.shape} (2, M)")

    # Filter flow pairs based on frames available in pose files
    print(f"\n  Filtering flow pairs based on available frames in pose files...")

    # Build mapping: original_frame_index → position_in_selected_frames for each camera
    frame_idx_to_pos = {}
    for cam_idx in range(args.num_cams):
        frame_idx_to_pos[cam_idx] = {}
        for pos, frame_idx in enumerate(all_original_frame_nums[cam_idx]):
            frame_idx_to_pos[cam_idx][frame_idx] = pos

    print(f"  Available frame indices per camera:")
    for cam_idx in range(args.num_cams):
        print(f"    Camera {cam_idx}: {len(all_original_frame_nums[cam_idx])} frames "
              f"(e.g., {all_original_frame_nums[cam_idx][:5]})")

    # Filter and remap flow pairs
    valid_flows = []
    valid_masks = []
    valid_ii = []
    valid_jj = []
    valid_cam_ii = []
    valid_cam_jj = []

    for k in range(len(frame_pairs[0])):
        cam_i = cam_pairs[0][k]
        cam_j = cam_pairs[1][k]
        frame_idx_i = frame_pairs[0][k]  # Original frame index (from all frames)
        frame_idx_j = frame_pairs[1][k]

        # Check if both frames exist in the selected frames from pose files
        if (frame_idx_i in frame_idx_to_pos[cam_i] and
            frame_idx_j in frame_idx_to_pos[cam_j]):

            valid_flows.append(flows[k])
            valid_masks.append(flow_masks[k])
            # Remap to new positions in selected frame arrays
            valid_ii.append(frame_idx_to_pos[cam_i][frame_idx_i])
            valid_jj.append(frame_idx_to_pos[cam_j][frame_idx_j])
            valid_cam_ii.append(cam_i)
            valid_cam_jj.append(cam_j)

    # Replace with filtered data
    flows = np.array(valid_flows)
    flow_masks = np.array(valid_masks)
    frame_pairs = np.array([valid_ii, valid_jj])
    cam_pairs = np.array([valid_cam_ii, valid_cam_jj])

    print(f"  Flow pairs after filtering: {len(valid_ii)} (kept {100*len(valid_ii)/len(frame_pairs[0]) if len(frame_pairs[0]) > 0 else 0:.1f}%)")
    print(f"  Filtered flows: {flows.shape}")

    # Concatenate data from all cameras
    images_concat = np.concatenate(all_images, axis=0)
    depths_concat = np.concatenate(all_depths, axis=0)
    poses_concat = np.concatenate(all_poses, axis=0)

    print(f"\n  Total frames: {images_concat.shape[0]}")
    print(f"  Frames per camera: {frames_per_cam}")

    # Convert global frame indices in flow pairs
    # frame_pairs are already global indices from preprocess_flow_multi.py
    # cam_pairs indicate which camera each frame belongs to

    # Convert depth to disparity
    disparity = 1.0 / (depths_concat + 1e-6)

    # Setup device
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"  Device:      {device}")

    # Convert to tensors
    print("\nPreparing tensors...")
    img_t = torch.from_numpy(np.ascontiguousarray(images_concat)).float().to(device) / 255.0
    disp_t = torch.from_numpy(disparity).float().to(device)
    poses_t = torch.from_numpy(poses_concat).float().to(device)
    flows_t = torch.from_numpy(np.ascontiguousarray(flows)).float().to(device)
    flow_masks_t = torch.from_numpy(np.ascontiguousarray(flow_masks)).float().to(device)

    ii = torch.from_numpy(frame_pairs[0]).long().to(device)
    jj = torch.from_numpy(frame_pairs[1]).long().to(device)
    cam_ii = torch.from_numpy(cam_pairs[0]).long().to(device)
    cam_jj = torch.from_numpy(cam_pairs[1]).long().to(device)

    # Setup intrinsics for each camera
    K_list = []
    K_inv_list = []
    for intrinsics in all_intrinsics:
        K = torch.eye(3, device=device)
        K[0, 0], K[1, 1] = intrinsics[0], intrinsics[1]
        K[0, 2], K[1, 2] = intrinsics[2], intrinsics[3]
        K[:2] *= RESIZE_FACTOR
        K_list.append(K)
        K_inv_list.append(torch.linalg.inv(K))

    # Downsample disparity
    init_disp = torch.nn.functional.interpolate(
        disp_t.unsqueeze(1), scale_factor=RESIZE_FACTOR, mode="bilinear"
    ).squeeze(1)
    disp_opt = init_disp.clone()

    # Compute foreground mask
    fg_alpha = compute_foreground_mask(init_disp[:, None]) > 0.2
    fg_alpha = fg_alpha.squeeze(1).float() + 0.2

    # Initialize uncertainty
    uncertainty = 0.5 * torch.ones_like(disp_opt).unsqueeze(1)

    # Setup normal computation
    compute_normals = [NormalGenerator(disp_opt.shape[-2], disp_opt.shape[-1])]
    init_disp = torch.clamp(init_disp, DEPTH_MIN, DEPTH_MAX)

    # ===== Phase 1: Optimize scale and shift (100 iterations) =====
    print("\n" + "=" * 80)
    print("Phase 1: Optimizing scale and shift (100 iterations)")
    print("=" * 80)

    log_scale = torch.zeros(init_disp.shape[0], device=device)
    shift = torch.zeros(init_disp.shape[0], device=device)

    log_scale.requires_grad = True
    shift.requires_grad = True
    uncertainty.requires_grad = True

    optimizer = torch.optim.Adam([
        {"params": log_scale, "lr": 1e-2},
        {"params": shift, "lr": 1e-2},
        {"params": uncertainty, "lr": 1e-2},
    ])

    for i in range(100):
        optimizer.zero_grad()
        scale = torch.exp(log_scale)

        disp_scaled = torch.clamp(
            disp_opt * scale[..., None, None] + shift[..., None, None],
            DEPTH_MIN, DEPTH_MAX
        )

        loss = consistency_loss_multi_cam(
            poses_t, K_list, K_inv_list, disp_scaled, init_disp,
            torch.clamp(uncertainty, 1e-4, DEPTH_MAX),
            flows_t, flow_masks_t, ii, jj, cam_ii, cam_jj,
            compute_normals, fg_alpha, args.num_cams, frames_per_cam,
            w_ratio=args.w_ratio, w_flow=args.w_flow, w_si=args.w_si,
            w_grad=args.w_grad, w_normal=args.w_normal,
        )

        loss.backward()
        for param in [uncertainty, log_scale, shift]:
            if param.grad is not None:
                param.grad = torch.nan_to_num(param.grad, nan=0.0)

        optimizer.step()
        if i % 10 == 0:
            print(f"  Step {i:3d}: loss = {loss.item():.6f}")

    # Apply scale and shift
    with torch.no_grad():
        scale_final = torch.exp(log_scale)[..., None, None]
        shift_final = shift[..., None, None]
        disp_opt = disp_opt * scale_final + shift_final
        init_disp = init_disp * scale_final + shift_final
        init_disp = torch.clamp(init_disp, DEPTH_MIN, DEPTH_MAX)

    # Skip saving Phase 1 intermediate results
    print("\n  Phase 1 complete (intermediate results not saved)")

    # ===== Phase 2: Optimize depth and uncertainty (200 iterations) =====
    print("\n" + "=" * 80)
    print("Phase 2: Optimizing depth and uncertainty (200 iterations)")
    print("=" * 80)

    disp_opt.requires_grad = True
    uncertainty.requires_grad = True

    optimizer = torch.optim.Adam([
        # {"params": disp_opt, "lr": 5e-3},
        # {"params": uncertainty, "lr": 5e-3},
        {"params": disp_opt, "lr": 1e-2},
        {"params": uncertainty, "lr": 5e-3},
    ])

    for i in range(200):
        optimizer.zero_grad()

        loss = consistency_loss_multi_cam(
            poses_t, K_list, K_inv_list,
            torch.clamp(disp_opt, DEPTH_MIN, DEPTH_MAX),
            init_disp,
            torch.clamp(uncertainty, 1e-4, DEPTH_MAX),
            flows_t, flow_masks_t, ii, jj, cam_ii, cam_jj,
            compute_normals, fg_alpha, args.num_cams, frames_per_cam,
            w_ratio=args.w_ratio, w_flow=args.w_flow, w_si=args.w_si,
            w_grad=args.w_grad, w_normal=args.w_normal,
        )

        loss.backward()
        for param in [disp_opt, uncertainty]:
            if param.grad is not None:
                param.grad = torch.nan_to_num(param.grad, nan=0.0)

        optimizer.step()
        if i % 50 == 0:
            print(f"  Step {i:3d}: loss = {loss.item():.6f}")

    # Skip saving Phase 2 intermediate results
    print("\n  Phase 2 complete (intermediate results not saved)")

    """
    # ===== Phase 2.5: Fix camera 1, optimize camera 2+ depths using cross-view flows (200 iterations) =====
    if args.num_cams > 1:
        print("\n" + "=" * 80)
        print("Phase 2.5: Fix camera 1, optimize camera 2+ depths using cross-view correspondences (200 iterations)")
        print("=" * 80)

        # Identify cross-view flow pairs (where cam_ii != cam_jj)
        cross_view_mask = cam_ii != cam_jj
        cross_view_indices = torch.where(cross_view_mask)[0]

        if len(cross_view_indices) > 0:
            print(f"  Found {len(cross_view_indices)} cross-view flow pairs")

            # Filter flows to only cross-view pairs
            ii_cross = ii[cross_view_indices]
            jj_cross = jj[cross_view_indices]
            cam_ii_cross = cam_ii[cross_view_indices]
            cam_jj_cross = cam_jj[cross_view_indices]
            flows_cross = flows_t[cross_view_indices]
            flow_masks_cross = flow_masks_t[cross_view_indices]

            # Create a mask for which frames to optimize (camera 2+ only)
            frames_cam1_end = frames_per_cam[0]  # First camera frames end at this index

            # Clone and detach to create leaf tensors
            disp_opt_cam1 = disp_opt[:frames_cam1_end].detach()  # Fix camera 1
            disp_opt_cam2plus = disp_opt[frames_cam1_end:].clone().detach()  # Optimize camera 2+
            disp_opt_cam2plus.requires_grad = True

            uncertainty_cam2plus = uncertainty[frames_cam1_end:].clone().detach()
            uncertainty_cam2plus.requires_grad = True

            optimizer_cross = torch.optim.Adam([
                {"params": disp_opt_cam2plus, "lr": 5e-3},
                {"params": uncertainty_cam2plus, "lr": 5e-3},
            ])

            for i in range(200):
                optimizer_cross.zero_grad()

                # Reconstruct full disparity with fixed camera 1 and optimized camera 2+
                disp_full = torch.cat([disp_opt_cam1, disp_opt_cam2plus], dim=0)
                uncertainty_full = torch.cat([
                    uncertainty[:frames_cam1_end].detach(),
                    uncertainty_cam2plus
                ], dim=0)

                # Compute loss only on cross-view flows
                loss = consistency_loss_multi_cam(
                    poses_t, K_list, K_inv_list,
                    torch.clamp(disp_full, DEPTH_MIN, DEPTH_MAX),
                    init_disp,
                    torch.clamp(uncertainty_full, 1e-4, DEPTH_MAX),
                    flows_cross, flow_masks_cross,
                    ii_cross, jj_cross, cam_ii_cross, cam_jj_cross,
                    compute_normals, fg_alpha, args.num_cams, frames_per_cam,
                    w_ratio=args.w_ratio, w_flow=args.w_flow, w_si=args.w_si,
                    w_grad=args.w_grad, w_normal=args.w_normal,
                )

                loss.backward()
                for param in [disp_opt_cam2plus, uncertainty_cam2plus]:
                    if param.grad is not None:
                        param.grad = torch.nan_to_num(param.grad, nan=0.0)

                optimizer_cross.step()

                if i % 50 == 0:
                    print(f"  Step {i:3d}: loss = {loss.item():.6f}")

            # Update disp_opt with optimized camera 2+ depths
            with torch.no_grad():
                disp_opt = torch.cat([disp_opt_cam1, disp_opt_cam2plus.detach()], dim=0)
                uncertainty = torch.cat([
                    uncertainty[:frames_cam1_end],
                    uncertainty_cam2plus.detach()
                ], dim=0)

            # Save Phase 2.5 results
            print("\n  Saving Phase 2.5 results...")
            phase25_dir = output_dir

            disp_phase25_upsampled = torch.nn.functional.interpolate(
                disp_opt.unsqueeze(1), scale_factor=2.0, mode="bilinear"
            ).squeeze(1)
            depth_phase25 = 1.0 / disp_phase25_upsampled
            depth_phase25_np = depth_phase25.cpu().numpy()

            frame_offset = 0
            for cam_idx in range(args.num_cams):
                cam_name = f"cam{cam_idx+1:02d}"
                num_frames = frames_per_cam[cam_idx]
                cam_phase25_dir = os.path.join(phase25_dir, f"{cam_name}_phase2.5_depth")
                Path(cam_phase25_dir).mkdir(parents=True, exist_ok=True)

                for local_idx in range(num_frames):
                    global_idx = frame_offset + local_idx
                    np.save(os.path.join(cam_phase25_dir, f"{local_idx:06d}_depth.npy"),
                           depth_phase25_np[global_idx].astype(np.float32))

                if cam_idx == 0:
                    print(f"  {cam_name}: Fixed (anchor trajectory)")
                else:
                    print(f"  {cam_name}: Optimized using cross-view flows")

                frame_offset += num_frames
            print(f"  Phase 2.5 depth maps saved to {phase25_dir}")

        else:
            print(f"  No cross-view flow pairs found, skipping Phase 2.5")
    else:
        print("\n  Skipping Phase 2.5: Only one camera present")
    """

    # ===== Phase 3: Alternating optimization of depth and pose refinement (300 iterations) =====
    print("\n" + "=" * 80)
    print("Phase 3: Alternating optimization of depth and per-camera pose refinement (300 iterations)")
    print("=" * 80)
    print(f"  Strategy: Alternating between depth and pose optimization")
    print(f"  Note: Depth optimization removes gauge freedom, all poses can be optimized")

    # Re-enable gradients for depth and uncertainty (they may have been detached in Phase 2.5)
    disp_opt = disp_opt.detach().clone()
    disp_opt.requires_grad = True
    uncertainty = uncertainty.detach().clone()
    uncertainty.requires_grad = True

    # Initialize pose perturbations in se(3) tangent space [total_frames, 6] = (wx, wy, wz, tx, ty, tz)
    total_frames = poses_t.shape[0]
    pose_delta = torch.zeros(total_frames, 6, device=device, dtype=torch.float32)
    pose_delta.requires_grad = True

    # Separate optimizers for depth and pose
    optimizer_depth = torch.optim.Adam([
        {"params": disp_opt, "lr": 5e-3},
        {"params": uncertainty, "lr": 5e-3},
    ])

    optimizer_pose = torch.optim.Adam([
        {"params": pose_delta, "lr": 5e-3},
    ])

    # Store original poses for regularization
    poses_orig = poses_t.clone()

    # Alternating optimization: 5 depth steps, then 1 pose step
    n_depth_steps = 2
    n_pose_steps = 1
    total_iterations = 300

    for i in range(total_iterations):
        # Apply pose perturbations using SE3 exponential map
        delta_se3 = SE3.exp(pose_delta)
        delta_matrices = delta_se3.matrix()  # [N, 4, 4]

        # Compose: T_new = T_orig @ exp(delta) (right multiplication)
        cam_c2w = torch.bmm(poses_t, delta_matrices)

        # Determine which parameters to optimize in this iteration
        # Alternate: optimize depth for n_depth_steps, then pose for n_pose_steps
        cycle_length = n_depth_steps + n_pose_steps
        cycle_position = i % cycle_length

        if cycle_position < n_depth_steps:
            # ===== Optimize depth and uncertainty (freeze pose) =====
            optimizer_depth.zero_grad()

            # Compute main consistency loss
            loss = consistency_loss_multi_cam(
                cam_c2w.detach(), K_list, K_inv_list,
                torch.clamp(disp_opt, DEPTH_MIN, DEPTH_MAX),
                init_disp,
                torch.clamp(uncertainty, 1e-4, DEPTH_MAX),
                flows_t, flow_masks_t, ii, jj, cam_ii, cam_jj,
                compute_normals, fg_alpha, args.num_cams, frames_per_cam,
                w_ratio=args.w_ratio, w_flow=args.w_flow, w_si=args.w_si,
                w_grad=args.w_grad, w_normal=args.w_normal,
            )

            loss.backward()

            # Clean up NaN gradients
            for param in [disp_opt, uncertainty]:
                if param.grad is not None:
                    param.grad = torch.nan_to_num(param.grad, nan=0.0)

            optimizer_depth.step()

            if i % 50 == 0:
                print(f"  Step {i:3d} [DEPTH]: loss = {loss.item():.6f}")

        else:
            # ===== Optimize pose (freeze depth) =====
            optimizer_pose.zero_grad()

            # Compute main consistency loss
            loss = consistency_loss_multi_cam(
                cam_c2w, K_list, K_inv_list,
                torch.clamp(disp_opt.detach(), DEPTH_MIN, DEPTH_MAX),
                init_disp,
                torch.clamp(uncertainty.detach(), 1e-4, DEPTH_MAX),
                flows_t, flow_masks_t, ii, jj, cam_ii, cam_jj,
                compute_normals, fg_alpha, args.num_cams, frames_per_cam,
                w_ratio=args.w_ratio, w_flow=args.w_flow, w_si=args.w_si,
                w_grad=args.w_grad, w_normal=args.w_normal,
            )

            # Add pose regularization (encourage small changes from original)
            pose_prior_loss = 0.1 * torch.mean(pose_delta ** 2)

            # Add per-camera temporal smoothness for trajectories
            pose_smooth_loss = 0.0
            frame_offset = 0
            for cam_idx in range(args.num_cams):
                num_frames = frames_per_cam[cam_idx]
                if num_frames > 1:
                    # Get camera translations and rotations for this camera
                    cam_start = frame_offset
                    cam_end = frame_offset + num_frames
                    cam_translations = cam_c2w[cam_start:cam_end, :3, 3]
                    cam_rotations = cam_c2w[cam_start:cam_end, :3, :3]

                    # Compute temporal smoothness for translation (2nd order)
                    translation_diff = cam_translations[1:] - cam_translations[:-1]
                    pose_smooth_loss += 0.01 * torch.mean(translation_diff ** 2)

                    # Compute temporal smoothness for rotation (2nd order)
                    # Measure rotation difference using Frobenius norm of R_i^T @ R_{i+1} - I
                    R_curr = cam_rotations[:-1]  # [N-1, 3, 3]
                    R_next = cam_rotations[1:]   # [N-1, 3, 3]
                    R_diff = torch.bmm(R_curr.transpose(-2, -1), R_next)  # R_i^T @ R_{i+1}
                    I = torch.eye(3, device=R_diff.device).unsqueeze(0)
                    rotation_diff = R_diff - I
                    # TODO: it seems without rotation loss, the result is better.
                    pose_smooth_loss += 0.001 * torch.mean(rotation_diff ** 2)

                frame_offset += num_frames

            total_loss = loss + pose_prior_loss + pose_smooth_loss

            total_loss.backward()

            # Clean up NaN gradients
            if pose_delta.grad is not None:
                pose_delta.grad = torch.nan_to_num(pose_delta.grad, nan=0.0)

            optimizer_pose.step()

            if i % 50 == 0 or (i % cycle_length == n_depth_steps):
                print(f"  Step {i:3d} [POSE]:  total_loss = {total_loss.item():.6f} "
                      f"(consistency = {loss.item():.6f}, "
                      f"pose_prior = {pose_prior_loss.item():.6f}, "
                      f"pose_smooth = {pose_smooth_loss if isinstance(pose_smooth_loss, float) else pose_smooth_loss.item():.6f})")

    # Update poses with optimized values
    with torch.no_grad():
        poses_t = cam_c2w.clone()

    # Skip saving Phase 3 intermediate results
    print("\n  Phase 3 complete (intermediate results not saved)")

    # Report pose changes per camera
    print(f"\n  Pose refinement summary:")
    frame_offset = 0
    for cam_idx in range(args.num_cams):
        cam_name = f"cam{cam_idx+1:02d}"
        num_frames = frames_per_cam[cam_idx]
        cam_start = frame_offset
        cam_end = frame_offset + num_frames

        pose_change = torch.norm(
            poses_t[cam_start:cam_end, :3, 3] - poses_orig[cam_start:cam_end, :3, 3],
            dim=-1
        )
        print(f"    {cam_name}: All {num_frames} frames optimized")
        print(f"      Avg translation change: {pose_change.mean().item():.4f} m, "
              f"Max: {pose_change.max().item():.4f} m")

        frame_offset += num_frames

    # ===== Save optimized depth maps =====
    print("\n" + "=" * 80)
    print("Saving optimized depth maps")
    print("=" * 80)

    disp_final = torch.nn.functional.interpolate(
        disp_opt.unsqueeze(1), scale_factor=2.0, mode="bilinear"
    ).squeeze(1)
    depth_final = 1.0 / disp_final
    depth_final_np = depth_final.detach().cpu().numpy()

    # Save per camera
    frame_offset = 0
    for cam_idx in range(args.num_cams):
        cam_name = f"cam{cam_idx+1:02d}"
        num_frames = frames_per_cam[cam_idx]

        cam_output_dir = os.path.join(output_dir, f"{cam_name}_depth")
        Path(cam_output_dir).mkdir(parents=True, exist_ok=True)

        for local_idx in range(num_frames):
            global_idx = frame_offset + local_idx
            original_frame_num = all_original_frame_nums[cam_idx][local_idx]

            # Use original frame number in filename
            opt_filename = f"{original_frame_num:06d}_opt_depth.npy"
            opt_filepath = os.path.join(cam_output_dir, opt_filename)

            np.save(opt_filepath, depth_final_np[global_idx].astype(np.float32))

        print(f"  {cam_name}: Saved {num_frames} depth maps to {cam_output_dir}")
        frame_offset += num_frames

    print(f"\n  Depth range: [{depth_final_np.min():.3f}, {depth_final_np.max():.3f}] meters")

    # Save optimized camera poses
    print("\n" + "=" * 80)
    print("Saving optimized camera poses")
    print("=" * 80)

    poses_np = poses_t.detach().cpu().numpy()
    frame_offset = 0

    for cam_idx in range(args.num_cams):
        cam_name = f"cam{cam_idx+1:02d}"
        num_frames = frames_per_cam[cam_idx]

        # Create output file path for this camera's poses
        poses_output_file = os.path.join(output_dir, f"{cam_name}_poses.txt")

        # Extract poses for this camera
        cam_start = frame_offset
        cam_end = frame_offset + num_frames
        cam_poses = poses_np[cam_start:cam_end]

        # Convert back to TUM format: timestamp tx ty tz qx qy qz qw
        with open(poses_output_file, 'w') as f:
            f.write("# timestamp tx ty tz qx qy qz qw\n")
            for local_idx in range(num_frames):
                original_frame_num = all_original_frame_nums[cam_idx][local_idx]

                # Extract translation and rotation from 4x4 matrix
                T = cam_poses[local_idx]
                translation = T[:3, 3]
                rotation_matrix = T[:3, :3]

                # Convert rotation matrix to quaternion using scipy
                rot = Rotation.from_matrix(rotation_matrix)
                quat = rot.as_quat()  # Returns [qx, qy, qz, qw] in scipy convention
                qx, qy, qz, qw = quat

                # Write in TUM format (using original frame number as timestamp)
                f.write(f"{original_frame_num} {translation[0]:.6f} {translation[1]:.6f} {translation[2]:.6f} "
                        f"{qx:.6f} {qy:.6f} {qz:.6f} {qw:.6f}\n")

        print(f"  {cam_name}: Saved optimized poses to {poses_output_file}")
        print(f"    All {num_frames} frames optimized")

        frame_offset += num_frames

    print("\n" + "=" * 80)
    print("Optimization complete!")
    print("=" * 80)
