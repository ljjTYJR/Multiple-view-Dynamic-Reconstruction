#!/usr/bin/env python3
"""UniDepth preprocessing for DROID-SLAM."""
import sys
import os
from pathlib import Path
import argparse

import cv2
import numpy as np
import torch
from tqdm import tqdm

sys.path.append(os.path.join(os.path.dirname(__file__), 'submodules', 'Unidepth'))
from unidepth.models import UniDepthV2


def load_model(device, model_size='l'):
    model = UniDepthV2.from_pretrained(f"lpiccinelli/unidepth-v2-vit{model_size}14")
    model.interpolation_mode = "bilinear"
    return model.to(device).eval()


def predict(model, bgr, scale=1.0):
    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    tensor = torch.from_numpy(rgb).permute(2, 0, 1)
    with torch.no_grad():
        pred = model.infer(tensor)
    depth = pred["depth"].squeeze().cpu().numpy() * scale
    intrinsics = pred["intrinsics"].squeeze().cpu().numpy()
    return depth, intrinsics


def save_npz(depth, intrinsics, path):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    np.savez(path, depth=depth.astype(np.float32), intrinsics=intrinsics.astype(np.float32))


def save_vis(depth, path):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    vmin, vmax = np.percentile(depth, [2, 98])
    norm = np.clip((depth - vmin) / (vmax - vmin + 1e-8), 0, 1)
    colored = cv2.applyColorMap((norm * 255).astype(np.uint8), cv2.COLORMAP_MAGMA)
    cv2.imwrite(path, colored)


def load_intrinsics(path):
    calib = np.loadtxt(path)
    if calib.ndim == 2:
        K, dist = calib[:3, :3], calib[4:] if len(calib) > 4 else None
    else:
        K = np.array([[calib[0], 0, calib[2]], [0, calib[1], calib[3]], [0, 0, 1]])
        dist = calib[4:] if len(calib) > 4 else None
    return K, dist


def undistort_resize(img, K, dist, target_px=384*512):
    if dist is not None and len(dist) > 0:
        img = cv2.undistort(img, K, dist)
    h, w = img.shape[:2]
    scale = np.sqrt(target_px / (h * w))
    if scale == 1.0:
        return img, K
    h1, w1 = int(h * scale), int(w * scale)
    img = cv2.resize(img, (w1, h1))
    img = img[:h1 - h1 % 8, :w1 - w1 % 8]

    # Scale intrinsics
    K_new = K.copy()
    K_new[0, 0] *= scale  # fx
    K_new[1, 1] *= scale  # fy
    K_new[0, 2] *= scale  # cx
    K_new[1, 2] *= scale  # cy

    return img, K_new


def preprocess_images(root_dir, intrinsic_dir):
    root = Path(root_dir)
    intr_path = Path(intrinsic_dir)
    cams = sorted([d for d in root.iterdir()
                   if d.is_dir() and d.name.startswith('cam') and not d.name.endswith('depth')])
    if not cams:
        raise RuntimeError(f"No cam* dirs in {root}")

    print(f"Cameras: {[c.name for c in cams]}")
    for cam in cams:
        intr_file = intr_path / f"{cam.name}_intrinsics.txt"
        if not intr_file.exists():
            print(f"Skip {cam.name}: no intrinsic file")
            continue

        K, dist = load_intrinsics(str(intr_file))
        imgs = []
        for ext in ['*.jpg', '*.png', '*.jpeg', '*.JPG', '*.PNG', '*.JPEG']:
            imgs.extend(cam.glob(ext))
        imgs = sorted(imgs)
        if not imgs:
            continue

        print(f"\n{cam.name}: {len(imgs)} images")
        K_new = None
        for img_path in tqdm(imgs, desc=f"{cam.name}"):
            img = cv2.imread(str(img_path))
            if img is None:
                continue
            img, K_new = undistort_resize(img, K, dist)
            cv2.imwrite(str(img_path), img)

        # Overwrite original intrinsics with scaled version
        if K_new is not None:
            intrinsics_vec = np.array([K_new[0, 0], K_new[1, 1], K_new[0, 2], K_new[1, 2]])
            np.savetxt(str(intr_file), intrinsics_vec, fmt='%.6f')


def process_video(video, outdir, model, stride, scale, vis):
    cap = cv2.VideoCapture(video)
    if not cap.isOpened():
        raise RuntimeError(f"Cannot open: {video}")

    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps = int(cap.get(cv2.CAP_PROP_FPS))
    print(f"{w}x{h} @ {fps}fps, {total} frames, stride={stride}")

    idx = done = 0
    for _ in tqdm(range(total), desc="Processing"):
        ret, frame = cap.read()
        if not ret:
            break
        if idx % stride == 0:
            depth, intrinsics = predict(model, frame, scale)
            save_npz(depth, intrinsics, f"{outdir}/unidepth/{idx:06d}.npz")
            if vis:
                save_vis(depth, f"{outdir}/unidepth_vis/{idx:06d}.png")
            done += 1
        idx += 1

    cap.release()
    print(f"Done: {done} frames -> {outdir}")


def process_images(imgdir, outdir, model, stride, scale, vis):
    imgs = []
    for ext in ['*.jpg', '*.png', '*.jpeg', '*.JPG', '*.PNG', '*.JPEG']:
        imgs.extend(Path(imgdir).glob(ext))
    imgs = sorted(imgs)[::stride]

    if not imgs:
        raise RuntimeError(f"No images in {imgdir}")

    print(f"{len(imgs)} images, stride={stride}")

    for img in tqdm(imgs, desc="Processing"):
        frame = cv2.imread(str(img))
        if frame is None:
            print(f"Skipped: {img}")
            continue

        depth, intrinsics = predict(model, frame, scale)
        save_npz(depth, intrinsics, f"{outdir}/unidepth/{img.stem}.npz")
        if vis:
            save_vis(depth, f"{outdir}/unidepth_vis/{img.stem}.png")

    print(f"Done: {len(imgs)} images -> {outdir}")


def main():
    p = argparse.ArgumentParser(description='UniDepth preprocessing and image undistortion/resizing')
    p.add_argument('--mode', default='both', choices=['both', 'depth', 'preprocess'],
                   help='Mode: both (preprocess+depth, default), depth only, or preprocess only')
    p.add_argument('--input', required=True, help='Root dir with cam0*/, video, or image dir')
    p.add_argument('--output', help='Output dir (auto if root has cam0*/)')
    p.add_argument('--intrinsic-dir', help='Directory with intrinsic files (required for both/preprocess mode)')
    p.add_argument('--stride', type=int, default=1, help='Process every Nth')
    p.add_argument('--model-size', default='l', choices=['s', 'l'])
    p.add_argument('--scale', type=float, default=1.0, help='Depth scale')
    p.add_argument('--no-vis', action='store_true', help='Skip vis')
    p.add_argument('--device', default='cuda', choices=['cuda', 'cpu'])
    args = p.parse_args()

    # Check if preprocessing is needed
    needs_preprocess = args.mode in ['both', 'preprocess']
    needs_depth = args.mode in ['both', 'depth']

    # Step 1: Preprocess images (undistort and resize)
    if needs_preprocess:
        if not args.intrinsic_dir:
            raise ValueError("--intrinsic-dir required")
        print("=" * 60)
        print("STEP 1: Undistort + resize")
        print("=" * 60)
        preprocess_images(args.input, args.intrinsic_dir)
        if not needs_depth:
            return
        print()

    # Step 2: Depth prediction using UniDepth
    if needs_depth:
        print("=" * 60)
        print("STEP 2: UniDepth")
        print("=" * 60)

    dev = torch.device('cuda' if torch.cuda.is_available() and args.device == 'cuda' else
                       'mps' if torch.backends.mps.is_available() else 'cpu')
    print(f"Device: {dev}")

    model = load_model(dev, args.model_size)
    print(f"Model: vit{args.model_size}14, scale={args.scale}")

    path = Path(args.input)
    if not path.exists():
        raise FileNotFoundError(f"Not found: {path}")

    # Auto-process cam* directories (exclude *depth dirs)
    if path.is_dir():
        cams = sorted([d for d in path.iterdir()
                      if d.is_dir() and d.name.startswith('cam') and not d.name.endswith('depth')])
        if cams:
            print(f"Cameras: {[c.name for c in cams]}")
            for cam in cams:
                out = path / f"{cam.name}_uni_depth"
                print(f"\n{cam.name} -> {out.name}")
                process_images(str(cam), str(out), model, args.stride, args.scale, not args.no_vis)
            # Cleanup
            del model
            torch.cuda.empty_cache()
            return

    # Manual mode
    if not args.output:
        raise ValueError("--output required")

    video_exts = {'.mp4', '.avi', '.mov', '.mkv', '.MP4', '.AVI', '.MOV', '.MKV'}
    if path.is_file() and path.suffix in video_exts:
        process_video(str(path), args.output, model, args.stride, args.scale, not args.no_vis)
    else:
        process_images(str(path), args.output, model, args.stride, args.scale, not args.no_vis)

    # Cleanup
    del model
    torch.cuda.empty_cache()


if __name__ == '__main__':
    main()
