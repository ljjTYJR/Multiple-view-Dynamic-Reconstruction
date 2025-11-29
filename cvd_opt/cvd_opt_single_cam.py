# Copyright 2025 DeepMind Technologies Limited
# Licensed under the Apache License, Version 2.0

"""Consistent video depth optimization for single camera with TUM poses and optical flow."""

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

    # Compute vertical and horizontal gradients of the difference
    v_grad = torch.abs(diff[..., :-2, 1:-1] - diff[..., 2:, 1:-1])
    h_grad = torch.abs(diff[..., 1:-1, :-2] - diff[..., 1:-1, 2:])

    # Compute gradients of prediction and ground truth
    pred_grad = (torch.abs(pred[..., :-2, 1:-1] - pred[..., 2:, 1:-1]) +
                 torch.abs(pred[..., 1:-1, :-2] - pred[..., 1:-1, 2:]))
    gt_grad = (torch.abs(gt[..., :-2, 1:-1] - gt[..., 2:, 1:-1]) +
               torch.abs(gt[..., 1:-1, :-2] - gt[..., 1:-1, 2:]))

    # Weight by gradient difference and depth proximity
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

    # Scale-invariant error: variance - square of mean
    loss = (torch.sum(log_diff ** 2, dim=-1) / num_pixels -
            torch.sum(log_diff, dim=-1) ** 2 / (num_pixels ** 2))
    return torch.mean(loss)


def compute_foreground_mask(disp, mode="sobel", beta=10.0):
    """
    Compute foreground mask based on depth edge detection.

    Args:
        disp: Disparity map [N, 1, H, W]
        mode: Gradient mode ("sobel" or "diff")
        beta: Edge sharpness parameter

    Returns:
        Alpha mask [N, 1, H, W] - high values at smooth regions, low at edges
    """
    grad = kornia.filters.spatial_gradient(disp, mode=mode, normalized=False)
    grad_mag = torch.sqrt(grad[:, :, 0] ** 2 + grad[:, :, 1] ** 2)
    alpha = torch.exp(-beta * grad_mag).detach()
    return alpha


def create_pixel_grid(H, W, device):
    """Create normalized pixel coordinate grid [1, H, W, 2]."""
    yy, xx = torch.meshgrid(torch.arange(H), torch.arange(W), indexing='ij')
    grid = torch.stack([xx, yy], dim=-1).float().to(device)
    return grid.unsqueeze(0)


def consistency_loss(
    cam_c2w,
    K,
    K_inv,
    disp_data,
    init_disp,
    uncertainty,
    flows,
    flow_masks,
    ii,
    jj,
    compute_normals,
    fg_alpha,
    w_ratio=1.0,
    w_flow=0.2,
    w_si=1.0,
    w_grad=2.0,
    w_normal=4.0,
):
    """
    Multi-view consistency loss for video depth optimization.

    Combines:
    - Flow reprojection loss
    - Depth consistency loss
    - Normal consistency loss
    - Gradient regularization loss
    - Scale-invariant prior loss

    Args:
        cam_c2w: Camera-to-world matrices [N, 4, 4]
        K: Camera intrinsic matrix [3, 3]
        K_inv: Inverse intrinsic matrix [3, 3]
        disp_data: Current disparity estimates [N, H, W]
        init_disp: Initial disparity from monocular depth [N, H, W]
        uncertainty: Per-pixel uncertainty [N, 1, H, W]
        flows: Optical flow between frame pairs [M, 2, H, W]
        flow_masks: Valid flow masks [M, 1, H, W]
        ii: Source frame indices [M]
        jj: Target frame indices [M]
        compute_normals: Normal computation module
        fg_alpha: Foreground mask [N, H, W]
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

    # Prepare flow data - convert to [M, H, W, 2] and [M, H, W]
    flows_hw = flows.permute(0, 2, 3, 1)
    flow_masks_hw = flow_masks.permute(0, 2, 3, 1).squeeze(-1)

    # Compute relative camera transformation: T_j^{-1} * T_i
    cam_i = torch.index_select(cam_c2w, dim=0, index=ii)
    cam_j = torch.index_select(cam_c2w, dim=0, index=jj)
    cam_i2j = torch.bmm(torch.linalg.inv(cam_j), cam_i)

    # Sample disparity from target frame j using optical flow
    pixel_locs = grid + flows_hw
    resize_factor = torch.tensor([W - 1.0, H - 1.0], device=grid.device)[None, None, None]
    normalized_locs = 2 * (pixel_locs / resize_factor) - 1.0  # [-1, 1]

    disp_j = torch.index_select(disp_data, dim=0, index=jj)[:, None]
    disp_sampled = torch.nn.functional.grid_sample(disp_j, normalized_locs, align_corners=True)

    # Get uncertainty for source frames
    uncertainty_i = torch.index_select(uncertainty, dim=0, index=ii).squeeze(1)

    # Backproject pixels from frame i to 3D using disparity
    grid_homo = torch.cat([grid, torch.ones_like(grid[..., :1])], dim=-1).unsqueeze(-1)
    disp_i = torch.index_select(disp_data, dim=0, index=ii)
    depth_i = 1.0 / torch.clamp(disp_i, DEPTH_MIN, DEPTH_MAX)
    pts_3d_i = depth_i[..., None, None] * (K_inv[None, None, None] @ grid_homo)

    # Transform 3D points from frame i to frame j
    R = cam_i2j[:, None, None, :3, :3]
    t = cam_i2j[:, None, None, :3, 3:4]
    pts_3d_j = (R @ pts_3d_i) + t
    depth_j_reproj = pts_3d_j[:, :, :, 2:3, 0]
    disp_j_reproj = 1.0 / torch.clamp(depth_j_reproj, 0.1, DEPTH_MAX)

    # Project 3D points to 2D in frame j
    pts_2d_j = K[None, None, None] @ pts_3d_j
    valid_depth = pts_2d_j[:, :, :, 2, 0] > 0.1
    flow_masks_valid = flow_masks_hw * valid_depth
    pts_2d_j = pts_2d_j[:, :, :, :2, 0] / torch.clamp(pts_2d_j[:, :, :, 2:, 0], DEPTH_MIN, DEPTH_MAX)

    disp_sampled = torch.clamp(disp_sampled, DEPTH_MIN, 1e2)
    disp_j_reproj = torch.clamp(disp_j_reproj, DEPTH_MIN, 1e2)

    # Depth consistency loss - penalize depth ratio mismatch
    ratio = torch.maximum(disp_sampled.squeeze() / disp_j_reproj.squeeze(),
                         disp_j_reproj.squeeze() / disp_sampled.squeeze())
    ratio_error = torch.abs(ratio - 1.0)

    loss_d_ratio = torch.sum(
        (ratio_error * uncertainty_i + ALPHA_MOTION * torch.log(1.0 / uncertainty_i)) * flow_masks_valid
    ) / (torch.sum(flow_masks_valid) + 1e-8)

    # Flow reprojection loss - penalize 2D projection error
    flow_error = torch.abs(pts_2d_j - pixel_locs)
    loss_flow = torch.sum(
        (flow_error * uncertainty_i[..., None] + ALPHA_MOTION * torch.log(1.0 / uncertainty_i[..., None]))
        * flow_masks_valid[..., None]
    ) / (torch.sum(flow_masks_valid) * 2.0 + 1e-8)

    # Scale-invariant prior loss
    loss_prior = si_loss(init_disp, disp_data)

    # Normal consistency loss - align normals with monocular prior
    pred_depth = 1.0 / torch.clamp(disp_data[:, None], DEPTH_MIN, DEPTH_MAX)
    init_depth = 1.0 / torch.clamp(init_disp[:, None], DEPTH_MIN, DEPTH_MAX)
    pred_normal = compute_normals[0](pred_depth, K_inv[None])
    init_normal = compute_normals[0](init_depth, K_inv[None])
    loss_normal = torch.mean(fg_alpha * (1.0 - torch.sum(pred_normal * init_normal, dim=1)))

    # Multi-scale gradient consistency loss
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

    # Weighted combination of all losses
    return (w_ratio * loss_d_ratio +
            w_flow * loss_flow +
            w_si * loss_prior +
            w_normal * loss_normal +
            w_grad * loss_grad)


def load_tum_poses(pose_file):
    """
    Load camera poses from TUM format file.

    Args:
        pose_file: Path to TUM pose file (format: timestamp tx ty tz qx qy qz qw)

    Returns:
        poses: [N, 4, 4] camera-to-world transformation matrices
    """
    pose_data = np.loadtxt(pose_file, skiprows=1)  # Skip header
    translations = pose_data[:, 1:4]  # [N, 3] - tx, ty, tz
    quaternions = pose_data[:, 4:8]   # [N, 4] - qx, qy, qz, qw

    # Convert to SE3 format: [tx, ty, tz, qx, qy, qz, qw]
    se3_data = np.concatenate([translations, quaternions], axis=1)
    poses_se3 = SE3(torch.from_numpy(se3_data).float())
    poses = poses_se3.matrix().cpu().numpy()  # [N, 4, 4] camera-to-world

    return poses


def load_images(image_dir, extension="png"):
    """
    Load images from directory.

    Args:
        image_dir: Directory containing images
        extension: Image file extension (png/jpg)

    Returns:
        images: [N, 3, H, W] RGB images
    """
    img_pattern = os.path.join(image_dir, f"*.{extension}")
    img_paths = sorted(glob(img_pattern))

    if not img_paths:
        raise ValueError(f"No {extension} images found in {image_dir}")

    images = []
    for img_path in img_paths:
        img = cv2.imread(img_path)  # BGR format
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        images.append(img)

    images = np.array(images).transpose(0, 3, 1, 2)  # [N, 3, H, W]
    return images


def load_depth_maps(depth_dir):
    """
    Load depth maps from directory.

    Args:
        depth_dir: Directory containing depth NPY files

    Returns:
        depths: [N, H, W] depth maps
    """
    depth_files = sorted(glob(os.path.join(depth_dir, "*_depth.npy")))

    if not depth_files:
        raise ValueError(f"No depth files found in {depth_dir}")

    depths = []
    for depth_file in depth_files:
        depth = np.load(depth_file)
        depths.append(depth)

    depths = np.array(depths)  # [N, H, W]
    return depths


def load_optical_flow(flow_dir):
    """
    Load optical flow data.

    Args:
        flow_dir: Directory containing flow files (flows.npy, flows_masks.npy, ii-jj.npy)

    Returns:
        Tuple of (flows, flow_masks, frame_pairs)
    """
    flows = np.load(os.path.join(flow_dir, "flows.npy"), allow_pickle=True)
    flow_masks = np.load(os.path.join(flow_dir, "flows_masks.npy"), allow_pickle=True).astype(np.float32)
    frame_pairs = np.load(os.path.join(flow_dir, "ii-jj.npy"), allow_pickle=True)

    return flows, flow_masks, frame_pairs


def load_intrinsics(intrinsics_file):
    """
    Load camera intrinsics from file.

    Args:
        intrinsics_file: Path to intrinsics file (format: fx fy cx cy on single line)

    Returns:
        intrinsics: [4] array containing [fx, fy, cx, cy]
    """
    intrinsics = np.loadtxt(intrinsics_file)  # [fx, fy, cx, cy]

    if intrinsics.shape != (4,):
        raise ValueError(f"Intrinsics file must contain exactly 4 values (fx fy cx cy), got shape {intrinsics.shape}")

    return intrinsics


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description='Single camera consistent video depth optimization')

    # Input paths
    parser.add_argument("--image_dir", type=str, required=True,
                        help="Directory containing input images (PNG or JPG)")
    parser.add_argument("--depth_dir", type=str, required=True,
                        help="Directory containing initial depth maps (*_depth.npy)")
    parser.add_argument("--pose_file", type=str, required=True,
                        help="TUM format pose file (timestamp tx ty tz qx qy qz qw)")
    parser.add_argument("--flow_dir", type=str, required=True,
                        help="Directory containing optical flow (flows.npy, flows_masks.npy, ii-jj.npy)")
    parser.add_argument("--intrinsics_file", type=str, required=True,
                        help="Camera intrinsics file containing: fx fy cx cy")

    # Output
    parser.add_argument("--output_dir", type=str, required=True,
                        help="Output directory for optimized depth maps")

    # Image format
    parser.add_argument("--image_ext", type=str, default="png", choices=["png", "jpg"],
                        help="Image file extension (default: png)")

    # Loss weights
    parser.add_argument("--w_ratio", type=float, default=1.0,
                        help="Depth ratio consistency loss weight (default: 1.0)")
    parser.add_argument("--w_flow", type=float, default=0.2,
                        help="Flow reprojection loss weight (default: 0.2)")
    parser.add_argument("--w_si", type=float, default=1.0,
                        help="Scale-invariant prior loss weight (default: 1.0)")
    parser.add_argument("--w_grad", type=float, default=2.0,
                        help="Gradient consistency loss weight (default: 2.0)")
    parser.add_argument("--w_normal", type=float, default=6.0,
                        help="Normal consistency loss weight (default: 6.0)")

    args = parser.parse_args()

    print("=" * 80)
    print("CVD Single Camera Optimization")
    print("=" * 80)
    print(f"  Image dir:       {args.image_dir}")
    print(f"  Depth dir:       {args.depth_dir}")
    print(f"  Pose file:       {args.pose_file}")
    print(f"  Flow dir:        {args.flow_dir}")
    print(f"  Intrinsics file: {args.intrinsics_file}")
    print(f"  Output dir:      {args.output_dir}")
    print(f"  Loss weights:    ratio={args.w_ratio}, flow={args.w_flow}, si={args.w_si}, "
          f"grad={args.w_grad}, normal={args.w_normal}")
    print("=" * 80)

    # Load data
    print("\nLoading data...")
    images = load_images(args.image_dir, args.image_ext)
    depths = load_depth_maps(args.depth_dir)
    poses = load_tum_poses(args.pose_file)
    flows, flow_masks, frame_pairs = load_optical_flow(args.flow_dir)
    intrinsics = load_intrinsics(args.intrinsics_file)

    print(f"  Images:          {images.shape} (N, C, H, W)")
    print(f"  Depths:          {depths.shape} (N, H, W)")
    print(f"  Poses:           {poses.shape} (N, 4, 4)")
    print(f"  Flows:           {flows.shape} (M, 2, H, W)")
    print(f"  Frame pairs:     {frame_pairs.shape} (2, M)")
    print(f"  Intrinsics:      fx={intrinsics[0]:.2f}, fy={intrinsics[1]:.2f}, "
          f"cx={intrinsics[2]:.2f}, cy={intrinsics[3]:.2f}")

    # Verify data consistency
    assert images.shape[0] == depths.shape[0], "Number of images and depths must match"
    assert images.shape[0] == poses.shape[0], "Number of images and poses must match"
    assert images.shape[2:] == depths.shape[1:], "Image and depth resolutions must match"

    # Convert depth to disparity
    disparity = 1.0 / (depths + 1e-6)

    # Setup device
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"  Device:          {device}")

    # Convert to tensors
    print("\nPreparing tensors...")
    img_t = torch.from_numpy(np.ascontiguousarray(images)).float().to(device) / 255.0
    disp_t = torch.from_numpy(disparity).float().to(device)
    poses_t = torch.from_numpy(poses).float().to(device)
    flows_t = torch.from_numpy(np.ascontiguousarray(flows)).float().to(device)
    flow_masks_t = torch.from_numpy(np.ascontiguousarray(flow_masks)).float().to(device)

    ii = torch.from_numpy(frame_pairs[0]).long().to(device)
    jj = torch.from_numpy(frame_pairs[1]).long().to(device)

    # Setup intrinsics
    K_orig = torch.eye(3, device=device)
    K_orig[0, 0], K_orig[1, 1] = intrinsics[0], intrinsics[1]
    K_orig[0, 2], K_orig[1, 2] = intrinsics[2], intrinsics[3]

    # Downsample disparity to half resolution for efficiency
    init_disp = torch.nn.functional.interpolate(
        disp_t.unsqueeze(1), scale_factor=RESIZE_FACTOR, mode="bilinear"
    ).squeeze(1)
    disp_opt = init_disp.clone()

    # Compute foreground mask (high values = smooth regions, low = edges)
    fg_alpha = compute_foreground_mask(init_disp[:, None]) > 0.2
    fg_alpha = fg_alpha.squeeze(1).float() + 0.2

    # Initialize uncertainty uniformly
    uncertainty = 0.5 * torch.ones_like(disp_opt).unsqueeze(1)

    # Scale intrinsic matrix to match downsampled resolution
    K = K_orig.clone()
    K[:2] *= RESIZE_FACTOR
    K_inv = torch.linalg.inv(K)

    # Setup normal computation
    compute_normals = [NormalGenerator(disp_opt.shape[-2], disp_opt.shape[-1])]
    init_disp = torch.clamp(init_disp, DEPTH_MIN, DEPTH_MAX)

    # ===== Phase 1: Optimize scale and shift alignment (100 iterations) =====
    print("\n" + "=" * 80)
    print("Phase 1: Optimizing scale and shift (100 iterations)")
    print("=" * 80)

    log_scale = torch.zeros(init_disp.shape[0], device=disp_opt.device)
    shift = torch.zeros(init_disp.shape[0], device=disp_opt.device)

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
        cam_c2w = poses_t
        scale = torch.exp(log_scale)

        # Apply scale and shift to disparity
        disp_scaled = torch.clamp(
            disp_opt * scale[..., None, None] + shift[..., None, None],
            DEPTH_MIN, DEPTH_MAX
        )

        loss = consistency_loss(
            cam_c2w, K, K_inv, disp_scaled, init_disp,
            torch.clamp(uncertainty, 1e-4, DEPTH_MAX),
            flows_t, flow_masks_t, ii, jj, compute_normals, fg_alpha,
            w_ratio=args.w_ratio, w_flow=args.w_flow, w_si=args.w_si,
            w_grad=args.w_grad, w_normal=args.w_normal,
        )

        loss.backward()
        # Clean up NaN gradients
        for param in [uncertainty, log_scale, shift]:
            if param.grad is not None:
                param.grad = torch.nan_to_num(param.grad, nan=0.0)

        optimizer.step()
        if i % 10 == 0:
            print(f"  Step {i:3d}: loss = {loss.item():.6f}")

    # Apply learned scale and shift to disparity
    with torch.no_grad():
        scale_final = torch.exp(log_scale)[..., None, None]
        shift_final = shift[..., None, None]
        disp_opt = disp_opt * scale_final + shift_final
        init_disp = init_disp * scale_final + shift_final
        init_disp = torch.clamp(init_disp, DEPTH_MIN, DEPTH_MAX)

    # ===== Phase 2: Optimize depth and uncertainty (400 iterations) =====
    print("\n" + "=" * 80)
    print("Phase 2: Optimizing depth and uncertainty (400 iterations)")
    print("=" * 80)

    disp_opt.requires_grad = True
    uncertainty.requires_grad = True

    optimizer = torch.optim.Adam([
        {"params": disp_opt, "lr": 5e-3},
        {"params": uncertainty, "lr": 5e-3},
    ])

    for i in range(400):
        optimizer.zero_grad()
        cam_c2w = poses_t

        loss = consistency_loss(
            cam_c2w, K, K_inv,
            torch.clamp(disp_opt, DEPTH_MIN, DEPTH_MAX),
            init_disp,
            torch.clamp(uncertainty, 1e-4, DEPTH_MAX),
            flows_t, flow_masks_t, ii, jj, compute_normals, fg_alpha,
            w_ratio=args.w_ratio, w_flow=args.w_flow, w_si=args.w_si,
            w_grad=args.w_grad, w_normal=args.w_normal,
        )

        loss.backward()
        # Clean up NaN gradients
        for param in [disp_opt, uncertainty]:
            if param.grad is not None:
                param.grad = torch.nan_to_num(param.grad, nan=0.0)

        optimizer.step()
        if i % 50 == 0:
            print(f"  Step {i:3d}: loss = {loss.item():.6f}")

    # ===== Phase 3: Joint optimization of depth, uncertainty, and poses (300 iterations) =====
    print("\n" + "=" * 80)
    print("Phase 3: Joint optimization with pose refinement (300 iterations)")
    print("  Fixed poses: frames 0-7 (anchor frames)")
    print("  Optimizing poses: frames 8+ (if available)")
    print("=" * 80)

    N_frames = poses_t.shape[0]
    N_fixed = 6  # Fix first 8 frames

    if N_frames > N_fixed:
        # Initialize pose perturbations in se(3) tangent space [N, 6] = (wx, wy, wz, tx, ty, tz)
        pose_delta = torch.zeros(N_frames, 6, device=device, dtype=torch.float32)
        pose_delta.requires_grad = True

        optimizer_joint = torch.optim.Adam([
            {"params": disp_opt, "lr": 5e-3},
            {"params": uncertainty, "lr": 5e-3},
            # {"params": pose_delta, "lr": 1e-5},  # Much smaller LR for poses
            {"params": pose_delta, "lr": 1e-3},  # Much smaller LR for poses
        ])

        # Store original poses for regularization
        poses_orig = poses_t.clone()

        for i in range(300):
            optimizer_joint.zero_grad()

            # Zero out deltas for first N_fixed frames (keep them fixed)
            with torch.no_grad():
                pose_delta.data[:N_fixed] = 0.0

            # Apply pose perturbations using SE3 exponential map
            # Convert 6D delta [N, 6] to SE3 transformation matrices [N, 4, 4]
            delta_se3 = SE3.exp(pose_delta)
            delta_matrices = delta_se3.matrix()  # [N, 4, 4]

            # Compose: T_new = T_orig @ exp(delta) (right multiplication)
            cam_c2w = torch.bmm(poses_t, delta_matrices)

            # Compute main consistency loss
            loss = consistency_loss(
                cam_c2w, K, K_inv,
                torch.clamp(disp_opt, DEPTH_MIN, DEPTH_MAX),
                init_disp,
                torch.clamp(uncertainty, 1e-4, DEPTH_MAX),
                flows_t, flow_masks_t, ii, jj, compute_normals, fg_alpha,
                w_ratio=args.w_ratio, w_flow=args.w_flow, w_si=args.w_si,
                w_grad=args.w_grad, w_normal=args.w_normal,
            )

            # Add pose regularization (encourage small changes from original)
            pose_prior_loss = 0.1 * torch.mean(pose_delta[N_fixed:] ** 2)

            # Add temporal smoothness for camera trajectory
            if N_frames > N_fixed + 1:
                cam_translations = cam_c2w[:, :3, 3]
                translation_diff = cam_translations[N_fixed+1:] - cam_translations[N_fixed:-1]
                pose_smooth_loss = 0.01 * torch.mean(translation_diff ** 2)
            else:
                pose_smooth_loss = 0.0

            total_loss = loss + pose_prior_loss + pose_smooth_loss

            total_loss.backward()

            # Clean up NaN gradients
            for param in [disp_opt, uncertainty, pose_delta]:
                if param.grad is not None:
                    param.grad = torch.nan_to_num(param.grad, nan=0.0)

            optimizer_joint.step()

            if i % 50 == 0:
                print(f"  Step {i:3d}: total_loss = {total_loss.item():.6f} "
                      f"(consistency = {loss.item():.6f}, "
                      f"pose_prior = {pose_prior_loss.item():.6f}, "
                      f"pose_smooth = {pose_smooth_loss if isinstance(pose_smooth_loss, float) else pose_smooth_loss.item():.6f})")

        # Update poses with optimized values
        with torch.no_grad():
            poses_t = cam_c2w.clone()

        # Report pose changes
        pose_change = torch.norm(poses_t[N_fixed:, :3, 3] - poses_orig[N_fixed:, :3, 3], dim=-1)
        print(f"\n  Pose refinement summary:")
        print(f"    Fixed frames: 0-{N_fixed-1}")
        print(f"    Optimized frames: {N_fixed}-{N_frames-1}")
        print(f"    Avg translation change: {pose_change.mean().item():.4f} meters")
        print(f"    Max translation change: {pose_change.max().item():.4f} meters")
    else:
        print(f"\n  Skipping Phase 3: Only {N_frames} frames available (need > {N_fixed} for pose optimization)")
        print(f"  Keeping all {N_frames} poses fixed.")

    # Upsample optimized disparity back to original resolution
    print("\n" + "=" * 80)
    print("Saving optimized depth maps")
    print("=" * 80)

    disp_final = torch.nn.functional.interpolate(
        disp_opt.unsqueeze(1), scale_factor=2.0, mode="bilinear"
    ).squeeze(1)
    depth_final = 1.0 / disp_final

    # Save optimized depth maps
    depth_final_np = depth_final.detach().cpu().numpy()
    Path(args.output_dir).mkdir(parents=True, exist_ok=True)

    # Get input depth filenames to match naming convention
    depth_input_files = sorted(glob(os.path.join(args.depth_dir, "*_depth.npy")))

    for frame_idx, depth_file in enumerate(depth_input_files):
        basename = os.path.basename(depth_file)
        opt_filename = basename.replace("_depth.npy", "_opt_depth.npy")
        opt_filepath = os.path.join(args.output_dir, opt_filename)

        # Save optimized depth
        np.save(opt_filepath, depth_final_np[frame_idx].astype(np.float32))

    print(f"  Saved {len(depth_final_np)} optimized depth maps to: {args.output_dir}")
    print(f"  Depth range: [{depth_final_np.min():.3f}, {depth_final_np.max():.3f}] meters")

    # Save optimized camera poses (if they were optimized)
    if N_frames > N_fixed:
        poses_output_file = os.path.join(args.output_dir, "optimized_poses.txt")
        poses_np = poses_t.detach().cpu().numpy()

        # Convert back to TUM format: timestamp tx ty tz qx qy qz qw
        with open(poses_output_file, 'w') as f:
            f.write("# timestamp tx ty tz qx qy qz qw\n")
            for frame_idx in range(N_frames):
                # Extract translation and rotation from 4x4 matrix
                T = poses_np[frame_idx]
                translation = T[:3, 3]
                rotation_matrix = T[:3, :3]

                # Convert rotation matrix to quaternion using scipy
                rot = Rotation.from_matrix(rotation_matrix)
                quat = rot.as_quat()  # Returns [qx, qy, qz, qw] in scipy convention
                qx, qy, qz, qw = quat

                # Write in TUM format (using frame index as timestamp)
                f.write(f"{frame_idx} {translation[0]:.6f} {translation[1]:.6f} {translation[2]:.6f} "
                        f"{qx:.6f} {qy:.6f} {qz:.6f} {qw:.6f}\n")

        print(f"  Saved optimized poses to: {poses_output_file}")
        print(f"    Frames 0-{N_fixed-1}: Original poses (fixed)")
        print(f"    Frames {N_fixed}-{N_frames-1}: Optimized poses")

    print("\n" + "=" * 80)
    print("Optimization complete!")
    print("=" * 80)
