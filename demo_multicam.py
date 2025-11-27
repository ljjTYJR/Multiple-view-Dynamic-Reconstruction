import sys
sys.path.append('droid_slam')

from tqdm import tqdm
import numpy as np
import torch
import lietorch
import cv2
import os
import glob
import time
import argparse
import json

from torch.multiprocessing import Process
from droid import Droid
from droid_async import DroidAsync

import torch.nn.functional as F
from pathlib import Path
from lietorch import SE3


def multi_camera_stream(imagedir_list, calib_list, stride):
    """ multi-camera generator - supports both video files and image directories for N cameras """

    n_cameras = len(imagedir_list)

    # Load calibrations for all cameras
    calib_data_list = [np.loadtxt(calib, delimiter=" ") for calib in calib_list]

    # Extract intrinsics and build K matrices for each camera
    intrinsics_list = []
    K_list = []
    for calib_data in calib_data_list:
        fx, fy, cx, cy = calib_data[:4]
        intrinsics_list.append((fx, fy, cx, cy))

        K = np.eye(3)
        K[0, 0], K[0, 2], K[1, 1], K[1, 2] = fx, cx, fy, cy
        K_list.append(K)

    # Check if inputs are video files or image directories
    video_exts = {".mp4", ".avi", ".mov", ".mkv", ".MP4", ".AVI", ".MOV", ".MKV"}
    is_video_list = [os.path.isfile(imagedir) and os.path.splitext(imagedir)[1] in video_exts
                     for imagedir in imagedir_list]

    if all(is_video_list):
        # All inputs are videos
        caps = []
        for imagedir in imagedir_list:
            cap = cv2.VideoCapture(imagedir)
            if not cap.isOpened():
                raise RuntimeError(f"Failed to open video: {imagedir}")
            caps.append(cap)

        t = 0
        frame_idx = 0
        while True:
            # Read frames from all cameras
            frames = []
            for cap in caps:
                ret, frame = cap.read()
                if not ret:
                    break
                frames.append(frame)

            # If any camera failed to read, stop
            if len(frames) != n_cameras:
                break

            # Apply stride by skipping frames
            if (frame_idx % stride) != 0:
                frame_idx += 1
                continue

            # Process all cameras
            images = []
            intrinsics_tensors = []
            for cam_idx, (frame, calib_data, K, (fx, fy, cx, cy)) in enumerate(
                    zip(frames, calib_data_list, K_list, intrinsics_list)):

                image = frame
                if len(calib_data) > 4:
                    image = cv2.undistort(image, K, calib_data[4:])

                h0, w0 = image.shape[:2]
                h1 = int(h0 * np.sqrt((384 * 512) / (h0 * w0)))
                w1 = int(w0 * np.sqrt((384 * 512) / (h0 * w0)))

                image = cv2.resize(image, (w1, h1))
                image = image[:h1 - h1 % 8, :w1 - w1 % 8]
                image = torch.as_tensor(image).permute(2, 0, 1)

                intrinsics = torch.as_tensor([fx, fy, cx, cy])
                intrinsics[0::2] *= (w1 / w0)
                intrinsics[1::2] *= (h1 / h0)

                images.append(image[None])
                intrinsics_tensors.append(intrinsics)

            yield t, images, intrinsics_tensors

            t += 1
            frame_idx += 1

        for cap in caps:
            cap.release()

    else:
        # Image directories
        image_lists = [sorted(os.listdir(imagedir))[::stride] for imagedir in imagedir_list]

        # Find minimum length across all cameras
        min_len = min(len(image_list) for image_list in image_lists)

        for t in range(min_len):
            # Process all cameras
            images = []
            intrinsics_tensors = []
            for cam_idx, (imagedir, image_list, calib_data, K, (fx, fy, cx, cy)) in enumerate(
                    zip(imagedir_list, image_lists, calib_data_list, K_list, intrinsics_list)):

                image = cv2.imread(os.path.join(imagedir, image_list[t]))
                if image is None:
                    continue

                if len(calib_data) > 4:
                    image = cv2.undistort(image, K, calib_data[4:])

                h0, w0, _ = image.shape
                h1 = int(h0 * np.sqrt((384 * 512) / (h0 * w0)))
                w1 = int(w0 * np.sqrt((384 * 512) / (h0 * w0)))

                image = cv2.resize(image, (w1, h1))
                image = image[:h1 - h1 % 8, :w1 - w1 % 8]
                image = torch.as_tensor(image).permute(2, 0, 1)

                intrinsics = torch.as_tensor([fx, fy, cx, cy])
                intrinsics[0::2] *= (w1 / w0)
                intrinsics[1::2] *= (h1 / h0)

                images.append(image[None])
                intrinsics_tensors.append(intrinsics)

            yield t, images, intrinsics_tensors

def save_reconstruction_all_multicam(scene_name, droid):
    """
    Save multi-camera reconstruction results (poses, depths, images) to disk.

    For multi-camera setups, data is stored per camera in a dictionary format.
    For single camera, saves in the original format for backward compatibility.

    Data structure in video buffer:
    - Camera 0: indices [0, buffer_size)
    - Camera 1: indices [buffer_size, 2*buffer_size)
    - Camera N: indices [N*buffer_size, (N+1)*buffer_size)
    """
    Path("reconstructions/{}".format(scene_name)).mkdir(parents=True, exist_ok=True)
    # Get number of cameras
    n_cameras = getattr(droid.video, 'camera_num', 1)
    buffer_size = getattr(droid.video, 'buffer_size', droid.video.counter.value)

    if n_cameras == 1:
        # Single camera - use original format for backward compatibility
        t = droid.video.counter.value
        w2cs = SE3(droid.video.poses[:t]).matrix().cpu().numpy()
        disps = 1.0 / (droid.video.disps_up[:t].cpu().numpy() + 1e-6)
        images = droid.video.images[:t].cpu().numpy()
        intrinsic = droid.video.intrinsics[0].cpu().numpy() * 8.0

        np.save("reconstructions/{}/intrinsic.npy".format(scene_name), intrinsic)
        np.save("reconstructions/{}/w2cs.npy".format(scene_name), w2cs)
        np.save("reconstructions/{}/disps.npy".format(scene_name), disps)
        np.save("reconstructions/{}/images.npy".format(scene_name), images)

        print(f"Saved single camera reconstruction: {t} frames")
    else:
        # Multi-camera - save as dictionary with per-camera data
        reconstruction_data = {}

        for cam_idx in range(n_cameras):
            offset = cam_idx * buffer_size
            # Get the number of valid frames for this camera
            # Assuming all cameras have same number of frames
            t = droid.video.counter.value

            cam_data = {
                'w2cs': SE3(droid.video.poses[offset:offset+t]).matrix().cpu().numpy(),
                'disps': 1.0 / (droid.video.disps_up[offset:offset+t].cpu().numpy() + 1e-6), # if not upsampled, by default it is 1.0 / (droid.video.disps[offset:offset+t].cpu().numpy() + 1e-6)
                'images': droid.video.images[offset:offset+t].cpu().numpy(),
                'intrinsics': droid.video.intrinsics[offset].cpu().numpy() * 8.0,
            }

            reconstruction_data[f'camera_{cam_idx}'] = cam_data
            print(f"Camera {cam_idx}: {t} frames")

        # Save the multi-camera data as a single npz file
        np.savez("reconstructions/{}/reconstruction_multicam.npz".format(scene_name),
                 **reconstruction_data)

        # Also save individual camera data for easier access
        for cam_idx in range(n_cameras):
            cam_dir = Path("reconstructions/{}/camera_{}".format(scene_name, cam_idx))
            cam_dir.mkdir(parents=True, exist_ok=True)

            cam_data = reconstruction_data[f'camera_{cam_idx}']
            np.save(str(cam_dir / "w2cs.npy"), cam_data['w2cs'])
            np.save(str(cam_dir / "disps.npy"), cam_data['disps'])
            np.save(str(cam_dir / "images.npy"), cam_data['images'])
            np.save(str(cam_dir / "intrinsic.npy"), cam_data['intrinsics'])

        print(f"Saved multi-camera reconstruction: {n_cameras} cameras, {t} frames each")

if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument("--imagedirs", type=str, help="path(s) to image directory/directories or video file(s), comma-separated")
    parser.add_argument("--calibs", type=str, help="path(s) to calibration file(s), comma-separated (single calib applies to all)")
    parser.add_argument("--t0", default=0, type=int, help="starting frame")
    parser.add_argument("--stride", default=1, type=int, help="frame stride")

    parser.add_argument("--model_type", type=str, default="megasam", choices=["megasam", "droid", "custom"], help="model type to use (determines default weights)")
    parser.add_argument("--weights", default="")
    parser.add_argument("--buffer", type=int, default=256)
    parser.add_argument("--image_size", default=[240, 320])

    parser.add_argument("--beta", type=float, default=0.3, help="weight for translation / rotation components of flow")
    # parser.add_argument("--filter_thresh", type=float, default=0.0, help="how much motion before considering new keyframe")
    parser.add_argument("--filter_thresh", type=float, default=2.4, help="how much motion before considering new keyframe")
    parser.add_argument("--warmup", type=int, default=8, help="number of warmup frames")
    # parser.add_argument("--keyframe_thresh", type=float, default=0.0, help="threshold to create a new keyframe")
    parser.add_argument("--keyframe_thresh", type=float, default=4.0, help="threshold to create a new keyframe")
    parser.add_argument("--frontend_thresh", type=float, default=16.0, help="add edges between frames whithin this distance")
    parser.add_argument("--frontend_window", type=int, default=25, help="frontend optimization window")
    parser.add_argument("--frontend_radius", type=int, default=2, help="force edges between frames within radius")
    parser.add_argument("--frontend_nms", type=int, default=1, help="non-maximal supression of edges")

    parser.add_argument("--backend_thresh", type=float, default=22.0)
    parser.add_argument("--backend_radius", type=int, default=2)
    parser.add_argument("--backend_nms", type=int, default=3)
    parser.add_argument("--upsample", action="store_true")
    parser.add_argument("--asynchronous", action="store_true")
    parser.add_argument("--frontend_device", type=str, default="cuda")
    parser.add_argument("--backend_device", type=str, default="cuda")
    parser.add_argument("--rr_vis", action="store_true")
    parser.add_argument("--reconstruction_path", help="path to saved reconstruction")
    parser.add_argument("--save", action="store_true", help="whether to save reconstruction")
    parser.add_argument("--scene_name", type=str, default="default_scene", help="name of the scene for saving reconstruction")
    args = parser.parse_args()

    MODEL_WEIGHTS = {
        "megasam": "weights/megasam_final.pth",
        "droid": "weights/droid.pth",
    }
    args.weights = MODEL_WEIGHTS[args.model_type]

    args.stereo = False
    torch.multiprocessing.set_start_method('spawn')

    droid = None

    # need high resolution depths
    if args.reconstruction_path is not None:
        args.upsample = True

    tstamps = []

    # Parse comma-separated imagedirs and calibration files
    imagedir_list = [p.strip() for p in args.imagedirs.split(',')]
    calib_list = [c.strip() for c in args.calibs.split(',')]

    N_cam = len(imagedir_list)
    print(f"Number of input image directories/videos: {N_cam}")

    # If only one calib is provided, use it for all imagedirs
    if len(calib_list) == 1 and len(imagedir_list) > 1:
        calib_list = calib_list * len(imagedir_list)

    if len(imagedir_list) != len(calib_list):
        raise ValueError(f"Number of imagedirs ({len(imagedir_list)}) must match number of calib files ({len(calib_list)})")

    # Check if we have multiple cameras
    if len(imagedir_list) >= 2:
        # Multi-camera mode
        stream = multi_camera_stream(imagedir_list, calib_list, args.stride)
        for (t, images, intrinsics_list) in tqdm(stream):
            if t < args.t0:
                continue

            if droid is None:
                args.image_size = [images[0].shape[2], images[0].shape[3]]
                args.n_cameras = len(imagedir_list)
                droid = DroidAsync(args) if args.asynchronous else Droid(args)

            droid.track_multi(t, images, intrinsics_list)

        result = droid.terminate_multi(multi_camera_stream(imagedir_list, calib_list, args.stride))
