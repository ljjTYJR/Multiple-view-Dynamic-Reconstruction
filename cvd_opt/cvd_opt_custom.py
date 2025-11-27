# Copyright 2025 DeepMind Technologies Limited
# Licensed under the Apache License, Version 2.0

"""Consistent video depth optimization using multi-view geometry and optical flow."""

import argparse
import os
from glob import glob
from pathlib import Path

import cv2
import kornia
import numpy as np
import torch
from lietorch import SE3

from geometry_utils import NormalGenerator

# Optimization constants
ALPHA_MOTION = 0.25
RESIZE_FACTOR = 0.5
# RESIZE_FACTOR = 1.0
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
    normalized_locs = 2 * (pixel_locs / resize_factor) - 1.0 #[-1, 1]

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

def load_scene_data(scene_dir, method_name):
    """
    Load all scene data including images, disparity, poses, and flow for all cameras.

    Args:
        scene_dir: Base scene directory (e.g., /path/to/dynamichuman1)
        method_name: Method subdirectory name (e.g., 'droid_poses', 'megasam_poses')

    Returns:
        Tuple of (images, disparity, intrinsics, poses, flows, flow_masks, frame_pairs, camera_names)
        where each array contains data from all cameras concatenated
    """
    method_path = os.path.join(scene_dir, method_name)

    # Detect all camera directories (e.g., cam01, cam02, ...), excluding *_depth directories
    camera_dirs = sorted([d for d in os.listdir(scene_dir)
                          if os.path.isdir(os.path.join(scene_dir, d)) and
                          d.startswith('cam') and not d.endswith('_depth')])

    # Filter to only cameras that have corresponding depth directories
    camera_names = []
    for cam_name in camera_dirs:
        depth_dir = os.path.join(method_path, f"{cam_name}_depth")
        if os.path.exists(depth_dir):
            camera_names.append(cam_name)

    if not camera_names:
        raise ValueError(f"No valid cameras found in {scene_dir} with depth in {method_path}")

    print(f"  Found {len(camera_names)} cameras: {', '.join(camera_names)}")

    all_images = []
    all_disparity = []
    all_intrinsics = []
    all_poses = []
    all_camera_indices = []  # Track which camera each frame belongs to

    # Load data for each camera
    for cam_idx, camera_name in enumerate(camera_names):
        # Load images from camera directory
        img_pattern = os.path.join(scene_dir, camera_name, "*.png")
        img_paths = sorted(glob(img_pattern))
        images = []
        for img_path in img_paths:
            img = cv2.imread(img_path)  # BGR format
            img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
            images.append(img)
        images = np.array(images).transpose(0, 3, 1, 2)  # [N, 3, H, W]

        # Load disparity from depth files
        depth_dir = os.path.join(method_path, f"{camera_name}_depth")
        depth_files = sorted(glob(os.path.join(depth_dir, "*_depth.npy")))
        depths = []
        for depth_file in depth_files:
            depth = np.load(depth_file)
            depths.append(depth)
        depths = np.array(depths)  # [N, H, W]
        disparity = 1.0 / (depths + 1e-6)  # Convert depth to disparity

        # Load intrinsics
        intrinsics_path = os.path.join(scene_dir, "intrinsics", f"{camera_name}_intrinsics.txt")
        intrinsics = np.loadtxt(intrinsics_path)  # [fx, fy, cx, cy]

        # Load poses from TUM format
        pose_path = os.path.join(method_path, f"{camera_name}_poses.txt")
        pose_data = np.loadtxt(pose_path, skiprows=1)  # Skip header
        # TUM format: timestamp tx ty tz qx qy qz qw
        # Extract translations and quaternions
        translations = pose_data[:, 1:4]  # [N, 3] - tx, ty, tz
        quaternions = pose_data[:, 4:8]   # [N, 4] - qx, qy, qz, qw

        # Convert to SE3 format (expects quaternions as [qw, qx, qy, qz] and combines with translation)
        # SE3 expects data as [N, 7] where each row is [tx, ty, tz, qx, qy, qz, qw]
        se3_data = np.concatenate([translations, quaternions], axis=1)  # [N, 7]
        poses_se3 = SE3(torch.from_numpy(se3_data).float())
        poses = poses_se3.matrix().cpu().numpy()  # [N, 4, 4] camera-to-world

        print(f"    {camera_name}: {len(images)} frames, resolution {images.shape[2:4]}")

        # Accumulate data
        all_images.append(images)
        all_disparity.append(disparity)
        all_intrinsics.append(intrinsics)
        all_poses.append(poses)
        all_camera_indices.extend([cam_idx] * len(images))

    # Concatenate all cameras
    images = np.concatenate(all_images, axis=0)  # [N_total, 3, H, W]
    disparity = np.concatenate(all_disparity, axis=0)  # [N_total, H, W]
    intrinsics = np.array(all_intrinsics)  # [n_cameras, 4]
    poses = np.concatenate(all_poses, axis=0)  # [N_total, 4, 4]
    camera_indices = np.array(all_camera_indices)  # [N_total]

    # Load precomputed optical flow
    flows = np.load(os.path.join(method_path, "flows.npy"), allow_pickle=True)
    flow_masks = np.load(os.path.join(method_path, "flows_masks.npy"), allow_pickle=True).astype(np.float32)
    frame_pairs = np.load(os.path.join(method_path, "ii-jj.npy"), allow_pickle=True)

    return images, disparity, intrinsics, poses, flows, flow_masks, frame_pairs, camera_names, camera_indices


def prepare_data(images, disparity, intrinsics, poses, flows, flow_masks, frame_pairs, camera_indices):
    """
    Convert numpy arrays to PyTorch tensors and prepare for optimization.

    Args:
        images: [N_total, 3, H, W] RGB images from all cameras
        disparity: [N_total, H, W] disparity maps
        intrinsics: [n_cameras, 4] intrinsics for each camera [fx, fy, cx, cy]
        poses: [N_total, 4, 4] camera poses
        flows: [M, 2, H, W] optical flow
        flow_masks: [M, 1, H, W] flow validity masks
        frame_pairs: [2, M] frame pair indices (ii, jj)
        camera_indices: [N_total] which camera each frame belongs to

    Returns:
        Tuple of tensors ready for optimization
    """
    device = torch.device('cuda')

    # Convert to tensors
    images_t = torch.from_numpy(np.ascontiguousarray(images)).float().to(device) / 255.0
    disp_t = torch.from_numpy(disparity).float().to(device)
    poses_t = torch.from_numpy(poses).float().to(device)
    flows_t = torch.from_numpy(np.ascontiguousarray(flows)).float().to(device)
    flow_masks_t = torch.from_numpy(np.ascontiguousarray(flow_masks)).float().to(device)
    camera_indices_t = torch.from_numpy(camera_indices).long().to(device)

    # Extract frame pair indices
    ii = torch.from_numpy(frame_pairs[0]).long().to(device)
    jj = torch.from_numpy(frame_pairs[1]).long().to(device)

    # Use first camera's intrinsics (assuming all cameras have same intrinsics)
    # If cameras have different intrinsics, this needs to be handled per-frame
    K = torch.eye(3, device=device)
    K[0, 0], K[1, 1] = intrinsics[0, 0], intrinsics[0, 1]
    K[0, 2], K[1, 2] = intrinsics[0, 2], intrinsics[0, 3]

    return images_t, disp_t, poses_t, flows_t, flow_masks_t, ii, jj, K, camera_indices_t


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description='Consistent video depth optimization')
    parser.add_argument("--scene_dir", type=str, required=True,
                        help="Base scene directory (e.g., /path/to/dynamichuman1)")
    parser.add_argument("--method_name", type=str, required=True,
                        help="Method subdirectory (e.g., 'droid_poses', 'megasam_poses')")
    parser.add_argument("--output_dir", type=str, default="outputs_cvd",
                        help="Output directory")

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

    scene_name = os.path.basename(args.scene_dir.rstrip('/'))
    print(f"Processing scene: {scene_name}")
    print(f"  Method: {args.method_name}")
    print(f"  Loss weights: ratio={args.w_ratio}, flow={args.w_flow}, si={args.w_si}, "
          f"grad={args.w_grad}, normal={args.w_normal}")

    # Load and prepare data (automatically detects all cameras)
    data = load_scene_data(args.scene_dir, args.method_name)
    images, disparity, intrinsics, poses, flows, flow_masks, frame_pairs, camera_names, camera_indices = data

    print(f"  Total frames: {len(images)} at resolution {images.shape[2:4]}")

    img_t, disp_t, poses_t, flows_t, flow_masks_t, ii, jj, K_orig, cam_idx_t = prepare_data(
        images, disparity, intrinsics, poses, flows, flow_masks, frame_pairs, camera_indices
    )

    # Downsample disparity to half resolution for efficiency
    init_disp = torch.nn.functional.interpolate(
        disp_t.unsqueeze(1), scale_factor=RESIZE_FACTOR, mode="bilinear"
    ).squeeze(1)
    # flows_t = torch.nn.functional.interpolate(
    #     flows_t, scale_factor=RESIZE_FACTOR, mode="bilinear"
    # ) * RESIZE_FACTOR
    # flow_masks_t = torch.nn.functional.interpolate(
    #     flow_masks_t, scale_factor=RESIZE_FACTOR, mode="bilinear"
    # )
    disp_opt = init_disp.clone()

    # Compute foreground mask (high values = smooth regions, low = edges)
    fg_alpha = compute_foreground_mask(init_disp[:, None]) > 0.2
    fg_alpha = fg_alpha.squeeze(1).float() + 0.2

    # Initialize uncertainty uniformly (not using motion mask)
    uncertainty = 0.5 * torch.ones_like(disp_opt).unsqueeze(1)

    # Scale intrinsic matrix to match downsampled resolution
    K = K_orig.clone()
    K[:2] *= RESIZE_FACTOR
    K_inv = torch.linalg.inv(K)

    # Setup normal computation
    compute_normals = [NormalGenerator(disp_opt.shape[-2], disp_opt.shape[-1])]
    init_disp = torch.clamp(init_disp, DEPTH_MIN, DEPTH_MAX)

    # ===== Phase 1: Optimize scale and shift alignment (100 iterations) =====
    print("\nPhase 1: Optimizing scale and shift...")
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
            print(f"  Step {i}: loss = {loss.item():.6f}")

    # Apply learned scale and shift to disparity
    with torch.no_grad():
        scale_final = torch.exp(log_scale)[..., None, None]
        shift_final = shift[..., None, None]
        disp_opt = disp_opt * scale_final + shift_final
        init_disp = init_disp * scale_final + shift_final
        init_disp = torch.clamp(init_disp, DEPTH_MIN, DEPTH_MAX)

    # ===== Phase 2: Optimize depth and uncertainty (400 iterations) =====
    print("\nPhase 2: Optimizing depth and uncertainty...")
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
            print(f"  Step {i}: loss = {loss.item():.6f}")

    # Upsample optimized disparity back to original resolution
    disp_final = torch.nn.functional.interpolate(
        disp_opt.unsqueeze(1), scale_factor=2.0, mode="bilinear"
    ).squeeze(1)
    depth_final = 1.0 / disp_final

    # Save optimized depth maps for each camera separately
    print("\nSaving optimized depth maps...")
    depth_final_np = depth_final.detach().cpu().numpy()
    cam_idx_np = cam_idx_t.cpu().numpy()

    method_path = os.path.join(args.scene_dir, args.method_name)
    for cam_idx, camera_name in enumerate(camera_names):
        # Get indices for this camera
        camera_mask = cam_idx_np == cam_idx
        camera_depths = depth_final_np[camera_mask]

        # Create output directory for optimized depths
        opt_depth_dir = os.path.join(method_path, f"{camera_name}_opt_depth")
        Path(opt_depth_dir).mkdir(parents=True, exist_ok=True)

        # Save each depth map with the same naming convention as input
        depth_input_dir = os.path.join(method_path, f"{camera_name}_depth")
        depth_files = sorted(glob(os.path.join(depth_input_dir, "*_depth.npy")))

        for frame_idx, depth_file in enumerate(depth_files):
            # Extract filename and replace _depth with _opt_depth
            basename = os.path.basename(depth_file)
            opt_filename = basename.replace("_depth.npy", "_opt_depth.npy")
            opt_filepath = os.path.join(opt_depth_dir, opt_filename)

            # Save optimized depth
            np.save(opt_filepath, camera_depths[frame_idx].astype(np.float32))

        print(f"  Saved {len(camera_depths)} optimized depth maps for {camera_name}")

    print(f"  Per-camera depth maps saved to: {method_path}/<camera>_opt_depth/")
