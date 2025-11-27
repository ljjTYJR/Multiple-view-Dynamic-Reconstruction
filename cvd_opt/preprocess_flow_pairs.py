#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0

import argparse
import sys
from pathlib import Path

import cv2
import numpy as np
import torch
import tqdm

sys.path.append('cvd_opt/core')
from raft import RAFT
from core.utils.utils import InputPadder


def warp_flow(img, flow):
    h, w = flow.shape[:2]
    flow_new = flow.copy()
    flow_new[:, :, 0] += np.arange(w)
    flow_new[:, :, 1] += np.arange(h)[:, np.newaxis]
    return cv2.remap(img, flow_new, None, cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT)


def resize_flow(flow, h, w):
    fh, fw = flow.shape[:2]
    flow[:, :, 0] *= float(w) / float(fw)
    flow[:, :, 1] *= float(h) / float(fh)
    return cv2.resize(flow, (w, h), cv2.INTER_LINEAR)


def load_image(path, target_size=None):
    img = cv2.imread(str(path))[..., ::-1]
    h0, w0, _ = img.shape

    if target_size:
        h1, w1 = target_size
    else:
        scale = np.sqrt((384 * 512) / (h0 * w0))
        h1, w1 = int(h0 * scale), int(w0 * scale)

    img = cv2.resize(img, (w1, h1))
    img = img[:h1 - h1 % 8, :w1 - w1 % 8].transpose(2, 0, 1)
    return img, (h0, w0)


def find_cameras(scene_dir):
    scene = Path(scene_dir)
    cam_dirs = sorted([d for d in scene.iterdir()
                       if d.is_dir() and d.name.startswith('cam') and not d.name.endswith('_depth')])

    if cam_dirs:
        return [(int(d.name[3:]), d) for d in cam_dirs]
    return [(0, scene)]


def load_images_from_dir(cam_dir, pattern='*.png'):
    imgs = sorted(cam_dir.glob(pattern))
    if not imgs and pattern == '*.png':
        imgs = sorted(cam_dir.glob('*.jpg'))
    return [str(img) for img in imgs]


def load_pairs_from_npz(npz_file, image_list):
    data = np.load(npz_file)
    ii, jj = data['ii'], data['jj']


    pairs, valid_ii, valid_jj = [], [], []
    n = len(image_list)

    for i, j in zip(ii, jj):
        if i < n and j < n:
            pairs.append((image_list[i], image_list[j]))
            valid_ii.append(i)
            valid_jj.append(j)
        else:
            print(f'Skip ({i},{j}): out of range')

    return np.array(valid_ii), np.array(valid_jj), pairs


def process_pairs(flow_model, ii, jj, pairs, args):
    print(f'Processing {len(pairs)} pairs')

    target_size = tuple(args.target_size) if args.target_size else None
    flows, masks = [], []

    for img1, img2 in tqdm.tqdm(pairs, desc='Processing pairs'):
        im1, _ = load_image(img1, target_size)
        im2, _ = load_image(img2, target_size)

        im1 = torch.as_tensor(im1[None]).float().cuda()
        im2 = torch.as_tensor(im2[None]).float().cuda()

        with torch.no_grad():
            padder = InputPadder(im1.shape)
            im1_p, im2_p = padder.pad(im1, im2)

            _, flow_up, _ = flow_model(
                torch.cat([im1_p, im2_p]),
                torch.cat([im2_p, im1_p]),
                iters=args.iters,
                test_mode=True,
            )

            fwd = flow_up[0].cpu().numpy().transpose(1, 2, 0)
            bwd = flow_up[1].cpu().numpy().transpose(1, 2, 0)

            if not args.save_full_res:
                h, w = flow_up.shape[-2] // 2, flow_up.shape[-1] // 2
                fwd = resize_flow(fwd, h, w)
                bwd = resize_flow(bwd, h, w)

            err = np.linalg.norm(fwd + warp_flow(bwd, fwd), axis=-1)
            mask = err < 1.0

            flows.append(fwd)
            masks.append(mask)

    out = Path(args.output_dir)
    out.mkdir(parents=True, exist_ok=True)

    np.save(out / 'flows.npy', np.float16(np.array(flows).transpose(0, 3, 1, 2))) # (N, 2, H, W)
    np.save(out / 'flows_masks.npy', np.array(masks)[:, None, ...]) # (N, 1, H, W)
    # ii-jj: paired index
    np.save(out / 'ii-jj.npy', np.stack([ii, jj]))

    print(f'Saved to {out}')


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--model', default='weights/raft-things.pth')
    p.add_argument('--small', action='store_true')
    p.add_argument('--pairs_npz', required=True)
    p.add_argument('--scene_dir', required=True, help='scene directory (auto-detects cam* subdirs)')
    p.add_argument('--method_name', required=True, help='method subdirectory')
    p.add_argument('--image_pattern', default='*.png')
    p.add_argument('--num_heads', type=int, default=1)
    p.add_argument('--position_only', action='store_true')
    p.add_argument('--position_and_content', action='store_true')
    p.add_argument('--mixed_precision', action='store_true')
    p.add_argument('--target_size', type=int, nargs=2)
    p.add_argument('--save_full_res', action='store_true')
    p.add_argument('--iters', type=int, default=22)
    args = p.parse_args()

    scene_name = Path(args.scene_dir).name
    cameras = find_cameras(args.scene_dir)
    print(f'Found {len(cameras)} camera(s): {[c[0] for c in cameras]}')

    model = torch.nn.DataParallel(RAFT(args))
    model.load_state_dict(torch.load(args.model))
    flow_model = model.module.cuda().eval()
    print(f'Loaded {args.model}\n')

    imgs_list = [] # load all images
    for cam_id, cam_dir in cameras:
        imgs = load_images_from_dir(cam_dir, args.image_pattern)
        imgs_list.extend(imgs)

    ii, jj, pairs = load_pairs_from_npz(Path(args.scene_dir) / args.method_name / args.pairs_npz, imgs_list)
    print(f'Loaded {len(pairs)} pairs from all cameras\n')

    # Set output directory to scene_dir/method_name
    args.output_dir = str(Path(args.scene_dir) / args.method_name)

    process_pairs(flow_model, ii, jj, pairs, args)


if __name__ == '__main__':
    main()