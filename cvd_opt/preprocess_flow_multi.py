# Copyright 2025 DeepMind Technologies Limited
# Licensed under the Apache License, Version 2.0

import argparse
import glob
import os
import sys
from pathlib import Path

import cv2
import numpy as np
import torch
import tqdm

sys.path.append('cvd_opt/core')
from raft import RAFT
from core.utils.utils import InputPadder

from functools import partial
autocast = partial(torch.autocast, device_type="cuda")

# UFM imports (optional)
try:
    from uniflowmatch.models.ufm import UniFlowMatch, UniFlowMatchConfidence
    UFM_AVAILABLE = True
except ImportError:
    UFM_AVAILABLE = False
    print("Warning: UFM not available. Install uniflowmatch to use --model_type ufm")


def warp_flow(img, flow):
    """Warp image using optical flow."""
    h, w = flow.shape[:2]
    flow_new = flow.copy()
    flow_new[:, :, 0] += np.arange(w)
    flow_new[:, :, 1] += np.arange(h)[:, np.newaxis]

    res = cv2.remap(img, flow_new, None, cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT)
    return res


def resize_flow(flow, img_h, img_w):
    """Resize flow field to target image dimensions."""
    flow_h, flow_w = flow.shape[:2]
    flow[:, :, 0] *= float(img_w) / float(flow_w)
    flow[:, :, 1] *= float(img_h) / float(flow_h)
    flow = cv2.resize(flow, (img_w, img_h), cv2.INTER_LINEAR)
    return flow


def load_ufm_model(model_path):
    """
    Load UFM optical flow model.

    Args:
        model_path: Either a local checkpoint path or HuggingFace model ID
                   (e.g., 'infinity1096/UFM-Base' or 'infinity1096/UFM-Refine')
    """
    if not UFM_AVAILABLE:
        raise ImportError("UFM not installed. Please install uniflowmatch to use UFM model.")

    # Try loading from HuggingFace Hub or local checkpoint
    if os.path.isfile(model_path):
        # Load from local checkpoint file
        print(f'Loading UFM from local checkpoint: {model_path}')
        model = UniFlowMatchConfidence.from_pretrained_ckpt(model_path)
    else:
        # Try loading from HuggingFace Hub
        print(f'Loading UFM from HuggingFace Hub: {model_path}')
        model = UniFlowMatchConfidence.from_pretrained(model_path)

    print(f'Loaded UFM checkpoint at {model_path}')

    # Move model to GPU and set to eval mode
    # Use .to() instead of .cuda() to properly handle dtype conversion
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = model.to(device)
    model.eval()

    return model


def compute_flow_ufm(model, image1, image2):
    """
    Compute optical flow using UFM model.
    Reference: droid_slam/wide_matcher.py:23-31

    Args:
        model: UFM model instance
        image1: First image tensor (B, C, H, W) in range [0, 255], uint8 or float
        image2: Second image tensor (B, C, H, W) in range [0, 255], uint8 or float

    Returns:
        flow: Optical flow tensor (B, 2, H, W)
        covisibility: Covisibility mask (B, H, W)
    """

    # Ensure uint8 dtype for UFM input
    img1 = torch.as_tensor(image1)
    img2 = torch.as_tensor(image2)

    with torch.no_grad():
        # Convert to torch tensors with uint8 dtype
        # UFM will handle conversion to bfloat16 internally during inference
        result = model.predict_correspondences_batched(
            source_image=img1,
            target_image=img2,
        )

    # Extract outputs: flow (B, 2, H, W), covisibility mask (B, H, W)
    return result.flow.flow_output, result.covisibility.mask


def compute_flow_raft(model, image1, image2, padder, flow_init=None):
    """Compute optical flow using RAFT model."""
    image1, image2 = padder.pad(image1, image2)

    with torch.no_grad():
        flow_low, flow_up, _ = model(image1, image2, iters=22, test_mode=True, flow_init=flow_init)

    return flow_low, flow_up


def process_flow_output(flow_fwd, flow_bwd, use_ufm):
    """
    Process flow output to standardized format.
    Returns: flow_up_fwd, flow_up_bwd, flow_low_fwd, flow_low_bwd
    """
    if use_ufm:
        # UFM outputs (B, 2, H, W) - extract and transpose
        flow_up_fwd = flow_fwd[0].cpu().numpy().transpose(1, 2, 0)
        flow_up_bwd = flow_bwd[0].cpu().numpy().transpose(1, 2, 0)

        h, w = flow_up_fwd.shape[:2]
        flow_low_fwd = resize_flow(flow_up_fwd.copy(), h // 8, w // 8)
        flow_low_bwd = resize_flow(flow_up_bwd.copy(), h // 8, w // 8)

        # Resize to half resolution for consistency
        flow_up_fwd = resize_flow(flow_up_fwd, h // 2, w // 2)
        flow_up_bwd = resize_flow(flow_up_bwd, h // 2, w // 2)
    else:
        # RAFT outputs
        flow_low_fwd = flow_fwd[0].cpu().numpy().transpose(1, 2, 0)
        flow_low_bwd = flow_fwd[1].cpu().numpy().transpose(1, 2, 0)

        flow_up_fwd = resize_flow(flow_bwd[0].cpu().numpy().transpose(1, 2, 0),
                                   flow_bwd.shape[-2] // 2, flow_bwd.shape[-1] // 2)
        flow_up_bwd = resize_flow(flow_bwd[1].cpu().numpy().transpose(1, 2, 0),
                                   flow_bwd.shape[-2] // 2, flow_bwd.shape[-1] // 2)

    return flow_up_fwd, flow_up_bwd, flow_low_fwd, flow_low_bwd


def compute_occlusion_mask(flow_fwd, flow_bwd, threshold=1.0):
    """Compute occlusion mask using forward-backward consistency."""
    bwd2fwd_flow = warp_flow(flow_bwd, flow_fwd)
    fwd_lr_error = np.linalg.norm(flow_fwd + bwd2fwd_flow, axis=-1)
    return fwd_lr_error < threshold


def compute_bidirectional_flow(img1, img2, flow_model, use_ufm, flow_init=None):
    """
    Compute bidirectional optical flow between two images.
    Returns: flow_up_fwd, flow_up_bwd, flow_low_fwd, flow_low_bwd, mask
    """
    padder = InputPadder(img1.shape)

    if use_ufm:
        flow_fwd, _ = compute_flow_ufm(flow_model, img1, img2)
        flow_bwd, _ = compute_flow_ufm(flow_model, img2, img1)
        flow_up_fwd, flow_up_bwd, flow_low_fwd, flow_low_bwd = process_flow_output(flow_fwd, flow_bwd, True)
    else:
        flow_low, flow_up = compute_flow_raft(flow_model,
                                               torch.cat([img1, img2], dim=0),
                                               torch.cat([img2, img1], dim=0),
                                               padder, flow_init)
        flow_up_fwd, flow_up_bwd, flow_low_fwd, flow_low_bwd = process_flow_output(flow_low, flow_up, False)

    mask = compute_occlusion_mask(flow_up_fwd, flow_up_bwd)
    return flow_up_fwd, flow_up_bwd, flow_low_fwd, flow_low_bwd, mask


def load_images(datapath, cam_idx, target_pixels=384 * 512):
    """Load and preprocess images from directory."""
    img_files = sorted(glob.glob(os.path.join(datapath, '*.png')) +
                      glob.glob(os.path.join(datapath, '*.jpg')))
    images = []
    for img_file in tqdm.tqdm(img_files, desc=f'Loading camera {cam_idx}'):
        img = cv2.imread(img_file)[..., ::-1]  # BGR to RGB
        h, w = img.shape[:2]
        scale = np.sqrt(target_pixels / (h * w))
        h_new, w_new = int(h * scale), int(w * scale)
        img = cv2.resize(img, (w_new, h_new))
        img = img[:h_new - h_new % 8, :w_new - w_new % 8].transpose(2, 0, 1)
        images.append(img)
    return np.array(images)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Preprocess optical flow using RAFT or UFM')
    parser.add_argument('--model', default='weights/raft-things.pth', help='Model checkpoint path')
    parser.add_argument('--model_type', default='raft', choices=['raft', 'ufm'],
                        help='Type of optical flow model to use')
    parser.add_argument('--small', action='store_true', help='use small RAFT model')
    parser.add_argument('--scene_name', type=str, required=True,
                        help='scene directory path (will auto-discover cam* subdirectories)')
    parser.add_argument('--datapath', required=False, nargs='+', default=None,
                        help='(Optional) path(s) to input image directories. If not provided, will auto-discover cam* dirs in scene_name')
    parser.add_argument('--num_heads', default=1, type=int, help='number of attention heads')
    parser.add_argument('--position_only', default=False, action='store_true',
                        help='only use position-wise attention')
    parser.add_argument('--position_and_content', default=False, action='store_true',
                        help='use position and content-wise attention')
    parser.add_argument('--mixed_precision', action='store_true', help='use mixed precision')
    args = parser.parse_args()

    # Auto-discover camera directories if datapath not provided
    if args.datapath is None:
        scene_dir = Path(args.scene_name)
        if not scene_dir.exists():
            raise ValueError(f"Scene directory does not exist: {args.scene_name}")

        # Find all cam* directories that don't end with _depth
        cam_dirs = sorted([
            str(d) for d in scene_dir.iterdir()
            if d.is_dir() and d.name.startswith('cam') and not d.name.endswith('_depth')
        ])

        if len(cam_dirs) == 0:
            raise ValueError(f"No cam* directories found in {args.scene_name}")

        args.datapath = cam_dirs
        print(f"Auto-discovered {len(cam_dirs)} camera directories:")
        for i, cam_dir in enumerate(cam_dirs):
            print(f"  Camera {i}: {cam_dir}")
    else:
        if isinstance(args.datapath, str):
            args.datapath = [args.datapath]

    # Load model
    if args.model_type == 'ufm':
        flow_model = load_ufm_model(args.model)
        use_ufm = True
    else:
        model = torch.nn.DataParallel(RAFT(args))
        model.load_state_dict(torch.load(args.model))
        print(f'Loaded RAFT checkpoint at {args.model}')
        flow_model = model.module
        flow_model.cuda()
        flow_model.eval()
        use_ufm = False

    # Load images from all directories
    num_cams = len(args.datapath)
    img_data_list = [load_images(path, i) for i, path in enumerate(args.datapath)]

    # Verify frame counts
    num_frames = [len(img_data) for img_data in img_data_list]
    if len(set(num_frames)) > 1:
        print(f"Warning: Different frame counts: {num_frames}")
    min_frames = min(num_frames)

    # Initialize storage for flow computation
    flows_arr_low_bwd = {}
    flows_arr_low_fwd = {}
    ii = []
    jj = []
    cam_ii = []  # Camera index for source frame
    cam_jj = []  # Camera index for target frame
    flows_arr_up = []
    masks_arr_up = []

    # 1. Compute temporal optical flow within each camera directory
    for cam_idx, img_data in enumerate(img_data_list):
        print(f"\nProcessing temporal flows for camera {cam_idx}...")
        # for step in [1, 2, 4, 8, 15]:
        # for step in [2, 4, 8, 15]:
        for step in [2, 4, 8]:
            for i in tqdm.tqdm(range(max(0, -step), img_data.shape[0] - max(0, step)),
                              desc=f'Camera {cam_idx}, temporal flow (step={step})'):
                # Prepare input images
                img1 = torch.as_tensor(np.ascontiguousarray(img_data[i:i + 1])).cuda()
                img2 = torch.as_tensor(np.ascontiguousarray(img_data[i + step:i + step + 1])).cuda()
                if not use_ufm:
                    img1, img2 = img1.float(), img2.float()

                # Get flow initialization for RAFT
                flow_init = None
                if not use_ufm and abs(step) > 1:
                    key_fwd, key_bwd = (cam_idx, i), (cam_idx, i + step)
                    if key_fwd in flows_arr_low_fwd and key_bwd in flows_arr_low_bwd:
                        flow_init = np.stack([flows_arr_low_fwd[key_fwd], flows_arr_low_bwd[key_bwd]], axis=0)
                        flow_init = torch.as_tensor(np.ascontiguousarray(flow_init)).float().cuda()
                        flow_init = flow_init.permute(0, 3, 1, 2)

                # Compute flow
                flow_up_fwd, flow_up_bwd, flow_low_fwd, flow_low_bwd, mask = \
                    compute_bidirectional_flow(img1, img2, flow_model, use_ufm, flow_init)

                # Store results
                ii.append(i)
                jj.append(i + step)
                cam_ii.append(cam_idx)
                cam_jj.append(cam_idx)
                flows_arr_low_fwd[(cam_idx, i)] = flow_low_fwd
                flows_arr_low_bwd[(cam_idx, i + step)] = flow_low_bwd
                flows_arr_up.append(flow_up_fwd)
                masks_arr_up.append(mask)

    # 2. Compute cross-directory optical flow for same-index frames and temporal steps
    if num_cams > 1:
        print(f"\nProcessing cross-directory flows between {num_cams} cameras...")
        # cross_camera_steps = [0, 1, 2]  # 0: same frame, 1/2: temporal offset
        cross_camera_steps = [0, 4]  # 0: same frame, 1/2: temporal offset

        for cam_i in range(num_cams):
            for cam_j in range(cam_i + 1, num_cams):
                print(f"Computing flows between camera {cam_i} and camera {cam_j}...")
                img_data_i, img_data_j = img_data_list[cam_i], img_data_list[cam_j]

                for step in cross_camera_steps:
                    desc = f'Cross-cam (cam{cam_i}<->cam{cam_j}, step={step})'
                    for idx_i in tqdm.tqdm(range(min_frames - step), desc=desc):
                        idx_j = idx_i + step

                        # Prepare input images
                        img1 = torch.as_tensor(np.ascontiguousarray(img_data_i[idx_i:idx_i + 1])).cuda()
                        img2 = torch.as_tensor(np.ascontiguousarray(img_data_j[idx_j:idx_j + 1])).cuda()
                        if not use_ufm:
                            img1, img2 = img1.float(), img2.float()

                        # Compute flow (no initialization for cross-directory)
                        flow_up_fwd, _, _, _, mask = compute_bidirectional_flow(img1, img2, flow_model, use_ufm)

                        # Store results
                        ii.append(idx_i)
                        jj.append(idx_j)
                        cam_ii.append(cam_i)
                        cam_jj.append(cam_j)
                        flows_arr_up.append(flow_up_fwd)
                        masks_arr_up.append(mask)

    # Save results directly in the scene directory
    output_dir = Path(args.scene_name)
    output_dir.mkdir(parents=True, exist_ok=True)

    flows = np.array(flows_arr_up).transpose(0, 3, 1, 2)
    masks = np.array(masks_arr_up)[:, None, ...]
    frame_idx = np.stack((ii, jj), axis=0)
    cam_idx = np.stack((cam_ii, cam_jj), axis=0)

    np.save(output_dir / 'flows.npy', np.float16(flows))
    np.save(output_dir / 'flows_masks.npy', masks)
    np.save(output_dir / 'ii-jj.npy', frame_idx)
    np.save(output_dir / 'cam_ii-jj.npy', cam_idx)

    print(f'\nResults saved to {output_dir}')
    print(f'  flows: {flows.shape}, masks: {masks.shape}')
    print(f'  frame_idx: {frame_idx.shape}, cam_idx: {cam_idx.shape}')
    if num_cams > 1:
        n_temporal = sum(1 for ci, cj in zip(cam_ii, cam_jj) if ci == cj)
        n_cross = sum(1 for ci, cj in zip(cam_ii, cam_jj) if ci != cj)
        print(f'  {num_cams} cameras: {n_temporal} temporal, {n_cross} cross-view flows')
