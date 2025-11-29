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
        flow_low, flow_up, _ = model(
            image1, image2,
            iters=22,
            test_mode=True,
            flow_init=flow_init,
        )

    return flow_low, flow_up


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Preprocess optical flow using RAFT or UFM')
    parser.add_argument('--model', default='weights/raft-things.pth', help='Model checkpoint path')
    parser.add_argument('--model_type', default='raft', choices=['raft', 'ufm'],
                        help='Type of optical flow model to use')
    parser.add_argument('--small', action='store_true', help='use small RAFT model')
    parser.add_argument('--scene_name', type=str, required=True, help='scene name for output')
    parser.add_argument('--datapath', required=True, help='path to input images')
    parser.add_argument('--num_heads', default=1, type=int, help='number of attention heads')
    parser.add_argument('--position_only', default=False, action='store_true',
                        help='only use position-wise attention')
    parser.add_argument('--position_and_content', default=False, action='store_true',
                        help='use position and content-wise attention')
    parser.add_argument('--mixed_precision', action='store_true', help='use mixed precision')
    args = parser.parse_args()

    # Load model based on type
    if args.model_type == 'ufm':
        flow_model = load_ufm_model(args.model)
        use_ufm = True
    else:
        # Load RAFT model
        model = torch.nn.DataParallel(RAFT(args))
        model.load_state_dict(torch.load(args.model))
        print(f'Loaded RAFT checkpoint at {args.model}')
        flow_model = model.module
        flow_model.cuda()
        flow_model.eval()
        use_ufm = False

    # Load and preprocess images
    scene_name = args.scene_name
    image_list = sorted(glob.glob(os.path.join(args.datapath, '*.png')))
    image_list += sorted(glob.glob(os.path.join(args.datapath, '*.jpg')))

    img_data = []
    for t, image_file in tqdm.tqdm(enumerate(image_list), desc='Loading images'):
        image = cv2.imread(image_file)[..., ::-1]  # Convert BGR to RGB
        h0, w0, _ = image.shape
        h1 = int(h0 * np.sqrt((384 * 512) / (h0 * w0)))
        w1 = int(w0 * np.sqrt((384 * 512) / (h0 * w0)))
        image = cv2.resize(image, (w1, h1))
        image = image[:h1 - h1 % 8, :w1 - w1 % 8].transpose(2, 0, 1)
        img_data.append(image)

    img_data = np.array(img_data)

    # Initialize storage for flow computation
    flows_arr_low_bwd = {}
    flows_arr_low_fwd = {}
    ii = []
    jj = []
    flows_arr_up = []
    masks_arr_up = []

    # Compute optical flow at multiple temporal steps
    for step in [1, 2, 4, 8, 15]:
        for i in tqdm.tqdm(range(max(0, -step), img_data.shape[0] - max(0, step)),
                          desc=f'Computing flow (step={step})'):
            if use_ufm:
                image1 = torch.as_tensor(np.ascontiguousarray(img_data[i:i + 1])).cuda()
                image2 = torch.as_tensor(np.ascontiguousarray(img_data[i + step:i + step + 1]))
                image2 = image2.cuda()

                ii.append(i)
                jj.append(i + step)

                padder = InputPadder(image1.shape)
                # UFM: Compute bidirectional flow separately (returns flow and covisibility)
                flow_fwd, cov_fwd = compute_flow_ufm(flow_model, image1, image2)
                flow_bwd, cov_bwd = compute_flow_ufm(flow_model, image2, image1)

                # UFM outputs high-res flow directly (B, 2, H, W)
                flow_up_fwd = flow_fwd[0].cpu().numpy().transpose(1, 2, 0)
                flow_up_bwd = flow_bwd[0].cpu().numpy().transpose(1, 2, 0)

                # Downsample for low-res flow storage
                h, w = flow_up_fwd.shape[:2]
                flow_low_fwd = resize_flow(flow_up_fwd.copy(), h // 8, w // 8)
                flow_low_bwd = resize_flow(flow_up_bwd.copy(), h // 8, w // 8)

                # Resize flow to half resolution for consistency with RAFT
                flow_up_fwd = resize_flow(flow_up_fwd, h // 2, w // 2)
                flow_up_bwd = resize_flow(flow_up_bwd, h // 2, w // 2)

            else:
                image1 = torch.as_tensor(np.ascontiguousarray(img_data[i:i + 1])).float().cuda()
                image2 = torch.as_tensor(np.ascontiguousarray(img_data[i + step:i + step + 1]))
                image2 = image2.float().cuda()

                ii.append(i)
                jj.append(i + step)

                padder = InputPadder(image1.shape)
                # RAFT: Use previous flow as initialization for longer temporal steps
                if np.abs(step) > 1 and i in flows_arr_low_fwd and (i + step) in flows_arr_low_bwd:
                    flow_init = np.stack([flows_arr_low_fwd[i], flows_arr_low_bwd[i + step]], axis=0)
                    flow_init = torch.as_tensor(np.ascontiguousarray(flow_init))
                    flow_init = flow_init.float().cuda().permute(0, 3, 1, 2)
                else:
                    flow_init = None

                # Compute bidirectional optical flow using RAFT
                flow_low, flow_up = compute_flow_raft(
                    flow_model,
                    torch.cat([image1, image2], dim=0),
                    torch.cat([image2, image1], dim=0),
                    padder,
                    flow_init=flow_init,
                )

                flow_low_fwd = flow_low[0].cpu().numpy().transpose(1, 2, 0)
                flow_low_bwd = flow_low[1].cpu().numpy().transpose(1, 2, 0)

                # Resize flow to half resolution
                flow_up_fwd = resize_flow(
                    flow_up[0].cpu().numpy().transpose(1, 2, 0),
                    flow_up.shape[-2] // 2,
                    flow_up.shape[-1] // 2,
                )
                flow_up_bwd = resize_flow(
                    flow_up[1].cpu().numpy().transpose(1, 2, 0),
                    flow_up.shape[-2] // 2,
                    flow_up.shape[-1] // 2,
                )

            # Compute occlusion mask using forward-backward consistency
            bwd2fwd_flow = warp_flow(flow_up_bwd, flow_up_fwd)
            fwd_lr_error = np.linalg.norm(flow_up_fwd + bwd2fwd_flow, axis=-1)
            fwd_mask_up = fwd_lr_error < 1.0

            # Store results
            flows_arr_low_bwd[i + step] = flow_low_bwd
            flows_arr_low_fwd[i] = flow_low_fwd
            flows_arr_up.append(flow_up_fwd)
            masks_arr_up.append(fwd_mask_up)

    # Save results
    iijj = np.stack((ii, jj), axis=0)
    flows_high = np.array(flows_arr_up).transpose(0, 3, 1, 2)
    flow_masks_high = np.array(masks_arr_up)[:, None, ...]

    output_dir = Path(f'./cache_flow/{scene_name}')
    output_dir.mkdir(parents=True, exist_ok=True)

    np.save(output_dir / 'flows.npy', np.float16(flows_high))
    np.save(output_dir / 'flows_masks.npy', flow_masks_high)
    np.save(output_dir / 'ii-jj.npy', iijj)

    print(f'\nFlow computation complete! Results saved to {output_dir}')
    print(f'  - flows.npy: {flows_high.shape}')
    print(f'  - flows_masks.npy: {flow_masks_high.shape}')
    print(f'  - ii-jj.npy: {iijj.shape}')
