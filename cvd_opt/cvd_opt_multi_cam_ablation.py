# Copyright 2025 DeepMind Technologies Limited
# Licensed under the Apache License, Version 2.0

"""Ablation: joint camera pose + depth optimization after Phase 1 scale/shift."""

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
    log_gt = torch.log(torch.clamp(gt, DEPTH_MIN, DEPTH_MAX)).view(gt.shape[0], -1)
    log_pred = torch.log(torch.clamp(pred, DEPTH_MIN, DEPTH_MAX)).view(pred.shape[0], -1)
    log_diff = log_gt - log_pred
    num_pixels = gt.shape[-2] * gt.shape[-1]
    loss = (torch.sum(log_diff ** 2, dim=-1) / num_pixels -
            torch.sum(log_diff, dim=-1) ** 2 / (num_pixels ** 2))
    return torch.mean(loss)


def compute_foreground_mask(disp, mode="sobel", beta=10.0):
    grad = kornia.filters.spatial_gradient(disp, mode=mode, normalized=False)
    grad_mag = torch.sqrt(grad[:, :, 0] ** 2 + grad[:, :, 1] ** 2)
    return torch.exp(-beta * grad_mag).detach()


def create_pixel_grid(H, W, device):
    yy, xx = torch.meshgrid(torch.arange(H), torch.arange(W), indexing='ij')
    return torch.stack([xx, yy], dim=-1).float().to(device).unsqueeze(0)


def consistency_loss_multi_cam(
    cam_c2w, K_list, K_inv_list, disp_data, init_disp, uncertainty,
    flows, flow_masks, ii, jj, cam_ii, cam_jj,
    compute_normals, fg_alpha, num_cams, frames_per_cam,
    w_ratio=1.0, w_flow=0.2, w_si=1.0, w_grad=2.0, w_normal=4.0,
):
    _, H, W = disp_data.shape
    grid = create_pixel_grid(H, W, disp_data.device)

    flows_hw = flows.permute(0, 2, 3, 1)
    flow_masks_hw = flow_masks.permute(0, 2, 3, 1).squeeze(-1)

    cam_offsets_tensor = torch.tensor(
        [0] + list(np.cumsum(frames_per_cam[:-1])), device=ii.device, dtype=torch.long
    )
    ii_global = ii + cam_offsets_tensor[cam_ii]
    jj_global = jj + cam_offsets_tensor[cam_jj]

    cam_i = torch.index_select(cam_c2w, dim=0, index=ii_global)
    cam_j = torch.index_select(cam_c2w, dim=0, index=jj_global)
    cam_i2j = torch.bmm(torch.linalg.inv(cam_j), cam_i)

    K_i_list, K_inv_i_list = [], []
    for flow_idx in range(len(ii)):
        cam_idx_i = cam_ii[flow_idx].item()
        K_i_list.append(K_list[cam_idx_i])
        K_inv_i_list.append(K_inv_list[cam_idx_i])
    K_i = torch.stack(K_i_list, dim=0)
    K_inv_i = torch.stack(K_inv_i_list, dim=0)

    pixel_locs = grid + flows_hw
    resize_factor = torch.tensor([W - 1.0, H - 1.0], device=grid.device)[None, None, None]
    normalized_locs = 2 * (pixel_locs / resize_factor) - 1.0

    disp_j = torch.index_select(disp_data, dim=0, index=jj_global)[:, None]
    disp_sampled = torch.nn.functional.grid_sample(disp_j, normalized_locs, align_corners=True)
    uncertainty_i = torch.index_select(uncertainty, dim=0, index=ii_global).squeeze(1)

    grid_homo = torch.cat([grid, torch.ones_like(grid[..., :1])], dim=-1).unsqueeze(-1)
    disp_i = torch.index_select(disp_data, dim=0, index=ii_global)
    depth_i = 1.0 / torch.clamp(disp_i, DEPTH_MIN, DEPTH_MAX)
    pts_3d_i = depth_i[..., None, None] * (K_inv_i[:, None, None] @ grid_homo)

    R = cam_i2j[:, None, None, :3, :3]
    t = cam_i2j[:, None, None, :3, 3:4]
    pts_3d_j = (R @ pts_3d_i) + t
    depth_j_reproj = pts_3d_j[:, :, :, 2:3, 0]
    disp_j_reproj = 1.0 / torch.clamp(depth_j_reproj, 0.1, DEPTH_MAX)

    pts_2d_j = K_i[:, None, None] @ pts_3d_j
    valid_depth = pts_2d_j[:, :, :, 2, 0] > 0.1
    flow_masks_valid = flow_masks_hw * valid_depth
    pts_2d_j = pts_2d_j[:, :, :, :2, 0] / torch.clamp(pts_2d_j[:, :, :, 2:, 0], DEPTH_MIN, DEPTH_MAX)

    disp_sampled = torch.clamp(disp_sampled, DEPTH_MIN, 1e2)
    disp_j_reproj = torch.clamp(disp_j_reproj, DEPTH_MIN, 1e2)

    ratio = torch.maximum(disp_sampled.squeeze() / disp_j_reproj.squeeze(),
                          disp_j_reproj.squeeze() / disp_sampled.squeeze())
    ratio_error = torch.abs(ratio - 1.0)
    loss_d_ratio = torch.sum(
        (ratio_error * uncertainty_i + ALPHA_MOTION * torch.log(1.0 / uncertainty_i)) * flow_masks_valid
    ) / (torch.sum(flow_masks_valid) + 1e-8)

    flow_error = torch.abs(pts_2d_j - pixel_locs)
    loss_flow = torch.sum(
        (flow_error * uncertainty_i[..., None] + ALPHA_MOTION * torch.log(1.0 / uncertainty_i[..., None]))
        * flow_masks_valid[..., None]
    ) / (torch.sum(flow_masks_valid) * 2.0 + 1e-8)

    loss_prior = si_loss(init_disp, disp_data)

    pred_depth = 1.0 / torch.clamp(disp_data[:, None], DEPTH_MIN, DEPTH_MAX)
    init_depth = 1.0 / torch.clamp(init_disp[:, None], DEPTH_MIN, DEPTH_MAX)
    pred_normal = compute_normals[0](pred_depth, K_inv_list[0][None])
    init_normal = compute_normals[0](init_depth, K_inv_list[0][None])
    loss_normal = torch.mean(fg_alpha * (1.0 - torch.sum(pred_normal * init_normal, dim=1)))

    loss_grad = 0.0
    for scale in range(4):
        sf = 1.0 / (2 ** scale)
        disp_pred_s = torch.nn.functional.interpolate(disp_data[:, None], scale_factor=sf, mode="nearest-exact")
        disp_init_s = torch.nn.functional.interpolate(init_disp[:, None], scale_factor=sf, mode="nearest-exact")
        uncertainty_s = torch.nn.functional.interpolate(uncertainty, scale_factor=sf, mode="nearest-exact")
        loss_grad += gradient_loss(torch.log(disp_pred_s), torch.log(disp_init_s), uncertainty_s)

    return (w_ratio * loss_d_ratio + w_flow * loss_flow +
            w_si * loss_prior + w_normal * loss_normal + w_grad * loss_grad)


def load_tum_poses(pose_file):
    pose_data = np.loadtxt(pose_file, skiprows=1)
    translations = pose_data[:, 1:4]
    quaternions = pose_data[:, 4:8]
    se3_data = np.concatenate([translations, quaternions], axis=1)
    poses_se3 = SE3(torch.from_numpy(se3_data).float())
    return poses_se3.matrix().cpu().numpy()


def load_images(image_dir, extension="png"):
    img_paths = sorted(glob(os.path.join(image_dir, f"*.{extension}")))
    if not img_paths:
        raise ValueError(f"No {extension} images found in {image_dir}")
    images = []
    for p in img_paths:
        img = cv2.imread(p)
        images.append(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
    return np.array(images).transpose(0, 3, 1, 2)


def load_depth_maps(depth_dir):
    depth_files = sorted(glob(os.path.join(depth_dir, "*_depth.npy")))
    if not depth_files:
        raise ValueError(f"No depth files found in {depth_dir}")
    return np.array([np.load(f) for f in depth_files])


def load_optical_flow_multi_cam(flow_dir):
    flows = np.load(os.path.join(flow_dir, "flows.npy"), allow_pickle=True)
    flow_masks = np.load(os.path.join(flow_dir, "flows_masks.npy"), allow_pickle=True).astype(np.float32)
    frame_pairs = np.load(os.path.join(flow_dir, "ii-jj.npy"), allow_pickle=True)
    cam_pairs = np.load(os.path.join(flow_dir, "cam_ii-jj.npy"), allow_pickle=True)
    return flows, flow_masks, frame_pairs, cam_pairs


def load_intrinsics(intrinsics_file):
    intrinsics = np.loadtxt(intrinsics_file)
    if intrinsics.shape != (4,):
        raise ValueError(f"Expected 4 values (fx fy cx cy), got shape {intrinsics.shape}")
    return intrinsics


def save_depth_maps(disp_opt, frames_per_cam, out_dir, scale_factor=2.0):
    disp_up = torch.nn.functional.interpolate(
        disp_opt.detach().unsqueeze(1), scale_factor=scale_factor, mode="bilinear"
    ).squeeze(1)
    depth_np = (1.0 / disp_up).cpu().numpy()

    frame_offset = 0
    for cam_idx, num_frames in enumerate(frames_per_cam):
        cam_name = f"cam{cam_idx+1:02d}"
        cam_dir = os.path.join(out_dir, f"{cam_name}_depth")
        Path(cam_dir).mkdir(parents=True, exist_ok=True)
        for local_idx in range(num_frames):
            np.save(os.path.join(cam_dir, f"{local_idx:06d}_depth.npy"),
                    depth_np[frame_offset + local_idx].astype(np.float32))
        frame_offset += num_frames
    return depth_np


def save_poses_tum(poses_np, frames_per_cam, out_dir):
    frame_offset = 0
    for cam_idx, num_frames in enumerate(frames_per_cam):
        cam_name = f"cam{cam_idx+1:02d}"
        out_file = os.path.join(out_dir, f"{cam_name}_poses.txt")
        with open(out_file, 'w') as f:
            f.write("# timestamp tx ty tz qx qy qz qw\n")
            for local_idx in range(num_frames):
                T = poses_np[frame_offset + local_idx]
                tx, ty, tz = T[:3, 3]
                qx, qy, qz, qw = Rotation.from_matrix(T[:3, :3]).as_quat()
                f.write(f"{local_idx} {tx:.6f} {ty:.6f} {tz:.6f} "
                        f"{qx:.6f} {qy:.6f} {qz:.6f} {qw:.6f}\n")
        print(f"  {cam_name}: Saved poses to {out_file}")
        frame_offset += num_frames


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description='Ablation: jointly optimize depth and camera poses after Phase 1'
    )
    parser.add_argument("--scene_dir", type=str, required=True)
    parser.add_argument("--flow_dir", type=str, default=None)
    parser.add_argument("--pose_method", type=str, required=True)
    parser.add_argument("--output_suffix", type=str, default="ablation_joint_opt_poses")
    parser.add_argument("--num_cams", type=int, required=True)
    parser.add_argument("--image_ext", type=str, default="png", choices=["png", "jpg"])
    parser.add_argument("--n_iters", type=int, default=300,
                        help="Joint optimization iterations after Phase 1 (default: 300)")
    # Loss weights
    parser.add_argument("--w_ratio", type=float, default=1.0)
    parser.add_argument("--w_flow", type=float, default=0.2)
    parser.add_argument("--w_si", type=float, default=0.1)
    parser.add_argument("--w_grad", type=float, default=0.2)
    parser.add_argument("--w_normal", type=float, default=1.0)
    # Pose regularization weights
    parser.add_argument("--w_pose_prior", type=float, default=0.0,
                        help="Pose prior regularization weight (default: 0.1)")
    parser.add_argument("--w_pose_smooth", type=float, default=0.0,
                        help="Pose temporal smoothness weight (default: 0.01)")

    args = parser.parse_args()

    if args.flow_dir is None:
        args.flow_dir = args.scene_dir

    method_base = args.pose_method.replace('_poses', '')
    output_dir = os.path.join(args.scene_dir, f"{method_base}_{args.output_suffix}")

    print("=" * 80)
    print("CVD Ablation: Joint Depth + Pose Optimization")
    print("=" * 80)
    print(f"  Scene dir:    {args.scene_dir}")
    print(f"  Pose method:  {args.pose_method}")
    print(f"  Output dir:   {output_dir}")
    print(f"  Num cameras:  {args.num_cams}")
    print(f"  Joint iters:  {args.n_iters}")
    print(f"  Loss weights: ratio={args.w_ratio}, flow={args.w_flow}, si={args.w_si}, "
          f"grad={args.w_grad}, normal={args.w_normal}")
    print(f"  Pose reg:     prior={args.w_pose_prior}, smooth={args.w_pose_smooth}")
    print("=" * 80)

    # ===== Load data =====
    print("\nLoading data...")
    all_images, all_depths, all_poses, all_intrinsics, frames_per_cam = [], [], [], [], []

    for cam_idx in range(args.num_cams):
        cam_name = f"cam{cam_idx+1:02d}"
        img_dir = os.path.join(args.scene_dir, cam_name)
        depth_dir = os.path.join(args.scene_dir, args.pose_method, f"{cam_name}_mono_depth")
        pose_file = os.path.join(args.scene_dir, args.pose_method, f"{cam_name}_poses.txt")
        intrinsics_file = os.path.join(args.scene_dir, "intrinsics", f"{cam_name}_intrinsics.txt")

        images = load_images(img_dir, args.image_ext)
        depths = load_depth_maps(depth_dir)
        poses = load_tum_poses(pose_file)
        intrinsics = load_intrinsics(intrinsics_file)

        print(f"  {cam_name}: images={images.shape}, depths={depths.shape}, poses={poses.shape}")
        all_images.append(images)
        all_depths.append(depths)
        all_poses.append(poses)
        all_intrinsics.append(intrinsics)
        frames_per_cam.append(len(images))

    flows, flow_masks, frame_pairs, cam_pairs = load_optical_flow_multi_cam(args.flow_dir)
    print(f"  Flows: {flows.shape}, Frame pairs: {frame_pairs.shape}, Cam pairs: {cam_pairs.shape}")

    depths_concat = np.concatenate(all_depths, axis=0)
    poses_concat = np.concatenate(all_poses, axis=0)
    disparity = 1.0 / (depths_concat + 1e-6)

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"  Device: {device}, Total frames: {depths_concat.shape[0]}")

    # ===== Prepare tensors =====
    disp_t = torch.from_numpy(disparity).float().to(device)
    poses_t = torch.from_numpy(poses_concat).float().to(device)
    flows_t = torch.from_numpy(np.ascontiguousarray(flows)).float().to(device)
    flow_masks_t = torch.from_numpy(np.ascontiguousarray(flow_masks)).float().to(device)
    ii = torch.from_numpy(frame_pairs[0]).long().to(device)
    jj = torch.from_numpy(frame_pairs[1]).long().to(device)
    cam_ii = torch.from_numpy(cam_pairs[0]).long().to(device)
    cam_jj = torch.from_numpy(cam_pairs[1]).long().to(device)

    K_list, K_inv_list = [], []
    for intrinsics in all_intrinsics:
        K = torch.eye(3, device=device)
        K[0, 0], K[1, 1] = intrinsics[0], intrinsics[1]
        K[0, 2], K[1, 2] = intrinsics[2], intrinsics[3]
        K[:2] *= RESIZE_FACTOR
        K_list.append(K)
        K_inv_list.append(torch.linalg.inv(K))

    init_disp = torch.nn.functional.interpolate(
        disp_t.unsqueeze(1), scale_factor=RESIZE_FACTOR, mode="bilinear"
    ).squeeze(1)
    disp_opt = init_disp.clone()

    fg_alpha = compute_foreground_mask(init_disp[:, None]) > 0.2
    fg_alpha = fg_alpha.squeeze(1).float() + 0.2
    uncertainty = 0.5 * torch.ones_like(disp_opt).unsqueeze(1)
    compute_normals = [NormalGenerator(disp_opt.shape[-2], disp_opt.shape[-1])]
    init_disp = torch.clamp(init_disp, DEPTH_MIN, DEPTH_MAX)

    # ===== Phase 1: Optimize scale and shift (100 iterations) =====
    print("\n" + "=" * 80)
    print("Phase 1: Optimizing scale and shift (100 iterations)")
    print("=" * 80)

    log_scale = torch.zeros(init_disp.shape[0], device=device, requires_grad=True)
    shift = torch.zeros(init_disp.shape[0], device=device, requires_grad=True)
    uncertainty.requires_grad = True

    optimizer = torch.optim.Adam([
        {"params": log_scale,   "lr": 1e-2},
        {"params": shift,       "lr": 1e-2},
        {"params": uncertainty, "lr": 1e-2},
    ])

    for i in range(100):
        optimizer.zero_grad()
        disp_scaled = torch.clamp(
            disp_opt * torch.exp(log_scale)[..., None, None] + shift[..., None, None],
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

    with torch.no_grad():
        scale_final = torch.exp(log_scale)[..., None, None]
        shift_final = shift[..., None, None]
        disp_opt = disp_opt * scale_final + shift_final
        init_disp = torch.clamp(init_disp * scale_final + shift_final, DEPTH_MIN, DEPTH_MAX)

    # Save Phase 1 results
    print("\n  Saving Phase 1 results...")
    phase1_dir = os.path.join(output_dir, "phase1")
    Path(phase1_dir).mkdir(parents=True, exist_ok=True)
    save_depth_maps(disp_opt, frames_per_cam, phase1_dir)
    print(f"  Phase 1 depth maps saved to {phase1_dir}")

    # ===== Ablation: Joint depth + pose optimization =====
    print("\n" + "=" * 80)
    print(f"Ablation: Jointly optimizing depth, uncertainty, and poses ({args.n_iters} iterations)")
    print("=" * 80)

    disp_opt = disp_opt.detach().clone().requires_grad_(True)
    uncertainty = uncertainty.detach().clone().requires_grad_(True)

    total_frames = poses_t.shape[0]
    pose_delta = torch.zeros(total_frames, 6, device=device, dtype=torch.float32, requires_grad=True)
    poses_orig = poses_t.clone()

    # optimizer_joint = torch.optim.Adam([
    #     {"params": disp_opt,    "lr": 5e-3},
    #     {"params": uncertainty, "lr": 5e-3},
    #     {"params": pose_delta,  "lr": 5e-3},
    # ])
    optimizer_joint = torch.optim.Adam([
        {"params": disp_opt,    "lr": 1e-2},
        {"params": uncertainty, "lr": 1e-2},
        {"params": pose_delta,  "lr": 1e-2},
    ])

    for i in range(args.n_iters):
        optimizer_joint.zero_grad()

        cam_c2w = torch.bmm(poses_t, SE3.exp(pose_delta).matrix())

        loss = consistency_loss_multi_cam(
            cam_c2w, K_list, K_inv_list,
            torch.clamp(disp_opt, DEPTH_MIN, DEPTH_MAX),
            init_disp,
            torch.clamp(uncertainty, 1e-4, DEPTH_MAX),
            flows_t, flow_masks_t, ii, jj, cam_ii, cam_jj,
            compute_normals, fg_alpha, args.num_cams, frames_per_cam,
            w_ratio=args.w_ratio, w_flow=args.w_flow, w_si=args.w_si,
            w_grad=args.w_grad, w_normal=args.w_normal,
        )

        pose_prior_loss = args.w_pose_prior * torch.mean(pose_delta ** 2)

        pose_smooth_loss = 0.0
        frame_offset = 0
        for cam_idx, num_frames in enumerate(frames_per_cam):
            if num_frames > 1:
                s, e = frame_offset, frame_offset + num_frames
                t_diff = cam_c2w[s:e, :3, 3][1:] - cam_c2w[s:e, :3, 3][:-1]
                pose_smooth_loss = pose_smooth_loss + args.w_pose_smooth * torch.mean(t_diff ** 2)
                R_curr = cam_c2w[s:e, :3, :3][:-1]
                R_next = cam_c2w[s:e, :3, :3][1:]
                R_diff = torch.bmm(R_curr.transpose(-2, -1), R_next)
                I = torch.eye(3, device=device).unsqueeze(0)
                pose_smooth_loss = pose_smooth_loss + 0.001 * torch.mean((R_diff - I) ** 2)
            frame_offset += num_frames

        total_loss = loss + pose_prior_loss + pose_smooth_loss
        total_loss.backward()

        for param in [disp_opt, uncertainty, pose_delta]:
            if param.grad is not None:
                param.grad = torch.nan_to_num(param.grad, nan=0.0)

        optimizer_joint.step()

        if i % 50 == 0:
            ps = pose_smooth_loss if isinstance(pose_smooth_loss, float) else pose_smooth_loss.item()
            print(f"  Step {i:3d}: total={total_loss.item():.6f}  "
                  f"consistency={loss.item():.6f}  "
                  f"pose_prior={pose_prior_loss.item():.6f}  "
                  f"pose_smooth={ps:.6f}")

    # ===== Save results =====
    print("\n" + "=" * 80)
    print("Saving ablation results")
    print("=" * 80)
    Path(output_dir).mkdir(parents=True, exist_ok=True)

    # Depth maps
    depth_np = save_depth_maps(disp_opt, frames_per_cam, output_dir)
    print(f"  Depth range: [{depth_np.min():.3f}, {depth_np.max():.3f}] m")

    # Optimized poses
    with torch.no_grad():
        poses_final = cam_c2w.clone()
    save_poses_tum(poses_final.cpu().numpy(), frames_per_cam, output_dir)

    # Report pose changes
    print(f"\n  Pose change summary:")
    frame_offset = 0
    for cam_idx, num_frames in enumerate(frames_per_cam):
        cam_name = f"cam{cam_idx+1:02d}"
        s, e = frame_offset, frame_offset + num_frames
        delta = torch.norm(poses_final[s:e, :3, 3] - poses_orig[s:e, :3, 3], dim=-1)
        print(f"    {cam_name}: avg_trans={delta.mean().item():.4f} m, max={delta.max().item():.4f} m")
        frame_offset += num_frames

    print("\n" + "=" * 80)
    print("Ablation complete!")
    print("=" * 80)
