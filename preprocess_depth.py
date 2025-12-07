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
    p = argparse.ArgumentParser(description='UniDepth preprocessing')
    p.add_argument('--input', required=True, help='Root dir with cam0*/, video, or image dir')
    p.add_argument('--output', help='Output dir (auto if root has cam0*/)')
    p.add_argument('--stride', type=int, default=1, help='Process every Nth')
    p.add_argument('--model-size', default='l', choices=['s', 'l'])
    p.add_argument('--scale', type=float, default=1.0, help='Depth scale')
    p.add_argument('--no-vis', action='store_true', help='Skip vis')
    p.add_argument('--device', default='cuda', choices=['cuda', 'cpu'])
    args = p.parse_args()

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
