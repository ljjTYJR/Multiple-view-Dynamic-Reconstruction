#!/usr/bin/env python3
"""DUSt3R optimization for multi-camera video datasets with TUM-format poses"""

import argparse
import os
import random
import sys
import warnings
from copy import deepcopy
from pathlib import Path

_DUST3R = Path(__file__).resolve().parent.parent / "submodules" / "dust3r"
if _DUST3R.exists():
    sys.path.insert(0, str(_DUST3R))

sys.path.append(os.path.join(os.path.dirname(__file__), '..', 'submodules', 'vggt'))

import cv2
import matplotlib.pyplot as plt
import numpy as np
import rerun as rr
import torch
import torch.nn.functional as F
import trimesh
from PIL import Image
from scipy.spatial.transform import Rotation

from dust3r.cloud_opt import PointCloudOptimizer
from dust3r.image_pairs import make_pairs
from dust3r.inference import inference
from dust3r.model import AsymmetricCroCo3DStereo
from dust3r.utils.device import to_numpy
from dust3r.utils.image import rgb, _resize_pil_image, ImgNorm

from vggt.models.vggt import VGGT
from vggt.utils.pose_enc import pose_encoding_to_extri_intri
from vggt.utils.geometry import unproject_depth_map_to_point_map
from vggt.utils.load_fn import load_and_preprocess_images_square

torch.backends.cuda.matmul.allow_tf32 = True
# Configure CUDA settings
torch.backends.cudnn.enabled = True
torch.backends.cudnn.benchmark = True
torch.backends.cudnn.deterministic = False

def seed_all(seed):
    random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

def crop_center(img, crop_width, crop_height):
    """Crop the center of the image."""
    h, w = img.shape[:2]
    cx, cy = w // 2, h // 2
    crop_width, crop_height = int(crop_width), int(crop_height)
    x1, x2 = max(cx - crop_width // 2, 0), min(cx + crop_width // 2, w)
    y1, y2 = max(cy - crop_height // 2, 0), min(cy + crop_height // 2, h)
    return img[y1:y2, x1:x2]

def crop_depth_maps(depth_map, depth_conf, intrinsic, target_width, target_height, pts=None, pts_conf=None):
    """
    Center crop depth maps, confidence maps, 3D points, and point confidence, and adjust intrinsic matrix accordingly.

    Args:
        depth_map: numpy array with shape (B, H, W, C) or (B, H, W)
        depth_conf: numpy array with shape (B, H, W, C) or (B, H, W)
        intrinsic: numpy array with shape (B, 3, 3) - camera intrinsic matrices
        target_width: target width for cropping
        target_height: target height for cropping
        pts: optional numpy array with shape (B, H, W, 3) - 3D points to crop
        pts_conf: optional numpy array with shape (B, H, W, C) or (B, H, W) - point confidence to crop

    Returns:
        tuple: (depth_map_cropped, depth_conf_cropped, intrinsic_cropped[, pts_cropped[, pts_conf_cropped]])
    """
    depth_map_cropped = []
    depth_conf_cropped = []
    intrinsic_cropped = []
    pts_cropped = [] if pts is not None else None
    pts_conf_cropped = [] if pts_conf is not None else None

    for i in range(depth_map.shape[0]):
        # Get original dimensions
        h, w = depth_map[i].shape[:2]

        # Calculate crop offset (top-left corner of the crop)
        cx, cy = w // 2, h // 2
        x1 = max(cx - target_width // 2, 0)
        y1 = max(cy - target_height // 2, 0)

        # Crop depth map
        depth_cropped = crop_center(depth_map[i], target_width, target_height)
        depth_map_cropped.append(depth_cropped)

        # Crop depth confidence
        conf_cropped = crop_center(depth_conf[i], target_width, target_height)
        depth_conf_cropped.append(conf_cropped)

        # Crop 3D points if provided
        if pts is not None:
            pts_crop = crop_center(pts[i], target_width, target_height)
            pts_cropped.append(pts_crop)

        # Crop point confidence if provided
        if pts_conf is not None:
            pts_conf_crop = crop_center(pts_conf[i], target_width, target_height)
            pts_conf_cropped.append(pts_conf_crop)

        # Adjust intrinsic matrix: subtract the crop offset from principal point
        intrinsic_adjusted = intrinsic[i].copy()
        intrinsic_adjusted[0, 2] -= x1  # cx -= x1
        intrinsic_adjusted[1, 2] -= y1  # cy -= y1
        intrinsic_cropped.append(intrinsic_adjusted)

    depth_map_cropped = np.stack(depth_map_cropped, axis=0)
    depth_conf_cropped = np.stack(depth_conf_cropped, axis=0)
    intrinsic_cropped = np.stack(intrinsic_cropped, axis=0)

    result = [depth_map_cropped, depth_conf_cropped, intrinsic_cropped]

    if pts is not None:
        pts_cropped = np.stack(pts_cropped, axis=0)
        result.append(pts_cropped)

    if pts_conf is not None:
        pts_conf_cropped = np.stack(pts_conf_cropped, axis=0)
        result.append(pts_conf_cropped)

    return tuple(result)

def run_VGGT(model, images, dtype, resolution=518):
    """
    Run VGGT model to predict camera parameters and depth maps.

    Args:
        model: VGGT model
        images: [B, 3, H, W] tensor of images
        dtype: data type for computation
        resolution: resolution for VGGT (default 518)

    Returns:
        extrinsic: [B, 4, 4] extrinsic matrices (camera from world, OpenCV convention)
        intrinsic: [B, 3, 3] intrinsic matrices
        depth_map: [B, H, W] depth maps
        depth_conf: [B, H, W] depth confidence maps
    """
    assert len(images.shape) == 4
    assert images.shape[1] == 3

    # Resize to fixed resolution for VGGT
    images = F.interpolate(images, size=(resolution, resolution), mode="bilinear", align_corners=False)

    with torch.no_grad():
        with torch.cuda.amp.autocast(dtype=dtype):
            images = images[None]  # add batch dimension
            aggregated_tokens_list, ps_idx = model.aggregator(images)

        # Predict Cameras
        pose_enc = model.camera_head(aggregated_tokens_list)[-1]
        # Extrinsic and intrinsic matrices, following OpenCV convention (camera from world)
        extrinsic, intrinsic = pose_encoding_to_extri_intri(pose_enc, images.shape[-2:])

        # Predict Depth Maps
        depth_map, depth_conf = model.depth_head(aggregated_tokens_list, images, ps_idx)

        pts, pts_conf = model.point_head(aggregated_tokens_list, images, ps_idx)

    extrinsic = extrinsic.squeeze(0).cpu().numpy()
    intrinsic = intrinsic.squeeze(0).cpu().numpy()
    depth_map = depth_map.squeeze(0).cpu().numpy()
    depth_conf = depth_conf.squeeze(0).cpu().numpy()
    pts = pts.squeeze(0).cpu().numpy()
    pts_conf = pts_conf.squeeze(0).cpu().numpy()
    return extrinsic, intrinsic, depth_map, depth_conf, pts, pts_conf

def load_tum_poses(path):
    """Load TUM format: timestamp tx ty tz qx qy qz qw -> (N, 4, 4) c2w matrices"""
    poses = []
    with open(path) as f:
        for line in f:
            if line.startswith('#') or len(line.strip().split()) != 8:
                continue
            _, tx, ty, tz, qx, qy, qz, qw = map(float, line.split())
            T = np.eye(4)
            T[:3, :3] = Rotation.from_quat([qx, qy, qz, qw]).as_matrix()
            T[:3, 3] = [tx, ty, tz]
            poses.append(T)
    return np.array(poses)


def load_multicam_dataset(scene_path, intrinsics_dict=None):
    """Load multi-camera dataset: cam_*/*.jpg + droid_poses/*.txt + intrinsics/*.txt

    Returns image paths instead of loading images into memory.
    """
    scene_path = Path(scene_path)
    cam_dirs = sorted([d for d in scene_path.iterdir()
                      if d.is_dir() and d.name.startswith('cam') and not d.name.endswith('_depth')])
    if not cam_dirs:
        raise ValueError(f"No cam_* dirs in {scene_path}")

    camera_names = [d.name for d in cam_dirs]
    n_cameras = len(camera_names)
    all_image_paths, all_poses = [], []
    fx_list, fy_list, cx_list, cy_list = [], [], [], []
    n_frames = H = W = None

    # Load intrinsics from files if not provided via dict
    if intrinsics_dict is None:
        intrinsics_dict = {}
        intrinsics_dir = scene_path / "intrinsics"
        if not intrinsics_dir.exists():
            raise ValueError(f"No intrinsics directory found at {intrinsics_dir}")

        for cam_name in camera_names:
            intrinsic_file = intrinsics_dir / f"{cam_name}_intrinsics.txt"
            if not intrinsic_file.exists():
                raise FileNotFoundError(f"Missing intrinsics file: {intrinsic_file}")

            with open(intrinsic_file) as f:
                params = list(map(float, f.read().strip().split()))
                if len(params) != 4:
                    raise ValueError(f"Expected 4 values in {intrinsic_file}, got {len(params)}")
                intrinsics_dict[cam_name] = params

    for cam_name in camera_names:
        if cam_name not in intrinsics_dict:
            raise ValueError(f"Missing intrinsics for {cam_name}")

        fx, fy, cx, cy = intrinsics_dict[cam_name]
        fx_list.extend([fx])
        fy_list.extend([fy])
        cx_list.extend([cx])
        cy_list.extend([cy])

        cam_dir = scene_path / cam_name
        pose_file = scene_path / "droid_poses" / f"{cam_name}_poses.txt"
        if not pose_file.exists():
            raise FileNotFoundError(f"Missing {pose_file}")

        img_files = sorted(cam_dir.glob("*.jpg")) or sorted(cam_dir.glob("*.png"))
        if not img_files:
            raise ValueError(f"No images in {cam_dir}")

        # Get image resolution from first image without loading all images
        first_img = cv2.imread(str(img_files[0]))
        if first_img is None:
            raise ValueError(f"Cannot read image: {img_files[0]}")
        curr_H, curr_W = first_img.shape[:2]
        curr_n = len(img_files)

        if n_frames is None:
            n_frames, H, W = curr_n, curr_H, curr_W
        else:
            if curr_n != n_frames:
                n_frames = min(n_frames, curr_n)
                img_files = img_files[:n_frames]
            if curr_H != H or curr_W != W:
                raise ValueError(f"{cam_name}: resolution mismatch ({curr_H}x{curr_W} vs {H}x{W})")

        # Store image paths instead of loading images
        all_image_paths.append([str(f) for f in img_files])

        poses_c2w = load_tum_poses(pose_file)
        if len(poses_c2w) < n_frames:
            pad = np.tile(np.eye(4), (n_frames - len(poses_c2w), 1, 1))
            poses_c2w = np.concatenate([poses_c2w, pad])
        poses_w2c = np.linalg.inv(poses_c2w[:n_frames])
        all_poses.append(poses_w2c)

    # Ensure all cameras have same number of frames
    all_image_paths = [paths[:n_frames] for paths in all_image_paths]
    all_poses = [p[:n_frames] for p in all_poses]

    extrinsics_tensor = torch.from_numpy(np.stack(all_poses)).float()

    return {
        'image_paths': all_image_paths,  # List[List[str]]: (n_cameras, n_frames) of image paths
        'n_frames': n_frames,
        'image_resolution': (H, W),
        'fx': torch.tensor(fx_list).float(),
        'fy': torch.tensor(fy_list).float(),
        'cx': torch.tensor(cx_list).float(),
        'cy': torch.tensor(cy_list).float(),
        'extrinsics': extrinsics_tensor,
        'camera_names': camera_names,
    }


def get_view_visibility(scene, pts):
    vis = np.zeros((len(scene.imgs), len(pts)), dtype=bool)
    poses = scene.get_im_poses().detach().cpu().numpy()
    extrinsics = np.linalg.inv(poses)
    focals = scene.get_focals().squeeze(-1).detach().cpu().numpy()
    pps = scene.get_principal_points().detach().cpu().numpy()
    depths = [d.detach().cpu().numpy() for d in scene.get_depthmaps(raw=False)]
    masks = [m.detach().cpu().numpy() for m in scene.get_masks()]

    for i, mask in enumerate(masks):
        depths[i] *= mask

    for i in range(len(scene.imgs)):
        p_world = np.c_[pts, np.ones(len(pts))]
        p_cam = extrinsics[i] @ p_world.T
        z = p_cam[2]
        x = p_cam[0] / z * focals[i, 0] + pps[i, 0]
        y = p_cam[1] / z * focals[i, 1] + pps[i, 1]
        xf, yf = np.floor(x).astype(int), np.floor(y).astype(int)
        xc, yc = np.ceil(x).astype(int), np.ceil(y).astype(int)
        h, w = depths[i].shape[:2]
        oob = (xf < 0) | (xc >= w) | (yf < 0) | (yc >= h) | (z < 0)

        z_map = np.stack([depths[i][yf[~oob], xf[~oob]], depths[i][yf[~oob], xc[~oob]],
                          depths[i][yc[~oob], xf[~oob]], depths[i][yc[~oob], xc[~oob]]])
        vis[i] = ~oob
        vis[i][~oob] = np.isclose(z[~oob], z_map.min(axis=0), rtol=0.001, atol=0.1)

    return vis


def export_scene(prefix, silent, scene, min_conf_thr=3, mask_sky=False, clean_depth=False, feats=None,
                 dump_exhaustive_data=False, save_ply=False, save_png_viz=False,
                 save_rerun_viz=False, rerun_radii=0.0002, frame_index=0, camera_names=None):
    scene = deepcopy(scene)
    if clean_depth:
        scene = scene.clean_pointcloud()
    if mask_sky:
        scene = scene.mask_sky()

    scene.min_conf_thr = float(scene.conf_trf(torch.tensor(min_conf_thr)))

    # Get depth maps
    depths = np.stack([to_numpy(d) for d in scene.get_depthmaps()])

    if not silent:
        print(f'Exporting depths to {prefix}')

    # Save individual depth maps as .npy files
    prefix_path = Path(prefix)
    output_dir = prefix_path.parent
    frame_name = prefix_path.name

    for i, depth in enumerate(depths):
        if camera_names is not None and i < len(camera_names):
            cam_name = camera_names[i]
        else:
            cam_name = f"view{i:02d}"
        output_depth_dir = output_dir / f"{cam_name}_depth"
        output_depth_dir.mkdir(exist_ok=True, parents=True)
        depth_filename = output_depth_dir / f"{frame_index:05d}_depth.npy"
        np.save(depth_filename, depth)
        if not silent:
            print(f'  Saved {depth_filename.name} with shape {depth.shape}')

    # Optionally save additional data if requested
    if dump_exhaustive_data or save_ply or save_png_viz or save_rerun_viz:
        pts3d = to_numpy(scene.get_pts3d())
        msk = to_numpy(scene.get_masks())
        imgs = to_numpy(scene.imgs)
        pts = np.concatenate([p[m] for p, m in zip(pts3d, msk)])
        col = np.concatenate([img[m] for img, m in zip(imgs, msk)])
        confs = np.stack([to_numpy(c) for c in scene.im_conf])
        msk = np.stack(msk)

        if dump_exhaustive_data:
            vis = get_view_visibility(scene, pts)
            out = {"depths": depths, "confs": confs, "cleaned_mask": msk,
                   "min_conf_thr": min_conf_thr, "mask_sky": mask_sky, "clean_depth": clean_depth}
            pts_view = np.concatenate([i * np.ones_like(p[:, :, 0])[m] for i, (p, m) in enumerate(zip(pts3d, msk))])
            out.update({"pts": pts, "pts_view": pts_view, "col": col, "vis": vis, "rgbs": imgs})
            if feats is not None:
                out["feats"] = feats
            np.savez(f"{prefix}__scene.npz", **out)

        if save_ply:
            trimesh.PointCloud(vertices=pts, colors=col).export(f"{prefix}__pc.ply")

        if frame_index == 0:
            np.savez(f"{prefix}__init_pt_cld.npz", data=np.c_[pts, col, np.ones((len(pts), 1))])

    if save_png_viz:
        cmap = plt.get_cmap('jet')
        d_viz = [d / max(dd.max() for dd in depths) for d in depths]
        c_viz = [cmap(c / max(cc.max() for cc in confs)) for c in confs]
        H, W, N = scene.imgs[0].shape[:2], len(scene.imgs)
        plt.figure(dpi=100, figsize=(4 * W / 100, N * H / 100))
        for i in range(N):
            for j, img in enumerate([scene.imgs[i], rgb(d_viz[i]), rgb(c_viz[i]), rgb(msk[i])]):
                plt.subplot(N, 4, 1 + 4 * i + j)
                plt.imshow(img)
                plt.axis('off')
        plt.tight_layout(pad=0)
        plt.savefig(f"{prefix}__viz.png")
        plt.close()

    if save_rerun_viz:
        rr.init("reconstruction", recording_id="v0.1")
        rr.log("world", rr.ViewCoordinates.RIGHT_HAND_Z_UP, static=True)
        rr.set_time_seconds("frame", 0)
        rr.log("world/xyz", rr.Arrows3D(vectors=[[1, 0, 0], [0, 2, 0], [0, 0, 3]],
                                        colors=[[255, 0, 0], [0, 255, 0], [0, 0, 255]]))
        rr.set_time_seconds("frame", frame_index / 30)
        for v in range(len(scene.imgs)):
            h, w = scene.imshape
            fx, fy = scene.get_focals().cpu().numpy()[v]
            cx, cy = scene.get_principal_points().detach().cpu().numpy()[v]
            K = np.array([[fx, 0, cx], [0, fy, cy], [0, 0, 1]])
            c2w = scene.get_im_poses().cpu().numpy()[v]
            rr.log(f"image/view-{v}/rgb", rr.Image(scene.imgs[v]))
            rr.log(f"image/view-{v}/depth", rr.DepthImage(depths[v], point_fill_ratio=0.2))
            rr.log(f"image/view-{v}", rr.Pinhole(image_from_camera=K, width=w, height=h))
            rr.log(f"image/view-{v}", rr.Transform3D(translation=c2w[:3, 3], mat3x3=c2w[:3, :3]))
            rr.log(f"point_cloud/duster-cleaned/view-{v}", rr.Points3D(pts, colors=col, radii=rerun_radii))
            rr.log(f"point_cloud/duster-raw/view-{v}",
                   rr.Points3D(positions=np.stack(pts3d).reshape(-1, 3),
                              colors=np.stack(imgs).reshape(-1, 3), radii=rerun_radii))
        rr.save(f"{prefix}__rerun_viz.rrd")


def tensor_to_pil(t):
    return Image.fromarray(t.permute(1, 2, 0).cpu().numpy())


def load_tensor_images(tensors, size, verbose=True):
    imgs, W1, H1 = [], None, None
    for i, t in enumerate(tensors):
        if not (isinstance(t, torch.Tensor) and t.dtype == torch.uint8 and
                t.ndim == 3 and t.shape[0] == 3):
            raise ValueError(f"Invalid tensor at {i}")

        img = tensor_to_pil(t)
        W1, H1 = img.size
        img = _resize_pil_image(img, round(size * max(W1/H1, H1/W1)) if size == 224 else size)
        W2, H2 = img.size
        if verbose:
            print(f' - tensor[{i}] {W1}x{H1} -> {W2}x{H2}')
        imgs.append({'img': ImgNorm(img)[None], 'true_shape': np.int32([img.size[::-1]]),
                     'idx': i, 'instance': str(i)})
    return imgs, (W1, H1, W2, H2)


def global_aligner(output, device, **kw):
    v1, v2, p1, p2 = [output[k] for k in 'view1 view2 pred1 pred2'.split()]
    return PointCloudOptimizer(v1, v2, p1, p2, **kw).to(device)


def run_duster(images_paths, output_path, fx, fy, cx, cy, extrinsics,
               model_name_or_path="weights/vggt-1b",
               device=torch.device('cuda' if torch.cuda.is_available() else 'cpu'),
               image_size=512, skip_if_output_already_exists=False, silent=False,
               dump_exhaustive_data=False, save_ply=False, save_png_viz=False,
               save_rerun_viz=False, rerun_radii=0.01, frame_selection=None,
               ga_lr=0.01, ga_schedule='linear', scenegraph_type="complete",
               use_known_poses_for_pairwise_pose_init=False, ga_niter=300,
               min_conf_thr=20, mask_sky=False, clean_depth=False, camera_names=None):

    seed_all(72)
    dtype = torch.bfloat16 if torch.cuda.get_device_capability()[0] >= 8 else torch.float16
    output_path = Path(output_path)
    output_path.mkdir(exist_ok=True, parents=True)

    print(f"Loading model from {args.model_path}")
    model = VGGT.from_pretrained(args.model_path)
    model.eval()
    model = model.to(device)

    n_views = len(images_paths)
    n_frames = len(images_paths[0])
    assert len(fx) == len(fy) == len(cx) == len(cy) == n_views

    if extrinsics.ndim == 3:
        extrinsics_per_frame = extrinsics.unsqueeze(1).expand(-1, n_views, -1, -1)
    elif extrinsics.ndim == 4:
        extrinsics_per_frame = extrinsics
    else:
        raise ValueError(f"Bad extrinsics shape: {extrinsics.shape}")

    known_focals = torch.stack([fx, fy], dim=-1)
    known_pp = torch.stack([cx, cy], dim=-1)

    if frame_selection is None:
        frame_selection = range(n_frames)

    for frame_idx in frame_selection:
        print(f"\nFrame {frame_idx:05d}/{n_frames:05d}")
        out_file = output_path / f"3d_model__{frame_idx:05d}__scene.npz"
        if skip_if_output_already_exists and out_file.exists():
            try:
                np.load(out_file)
                print("Skipping (exists)")
                continue
            except:
                pass

        image0 = images_paths[0][frame_idx]
        image1 = images_paths[1][frame_idx]
        img_load_resolution = 1024
        vggt_fixed_resolution = 518

        image_path_list0 = [image0, image1]
        images0, _ = load_and_preprocess_images_square(image_path_list0, img_load_resolution)
        images0 = images0.to(device)

        image_path_list1 = [image1, image0]
        images1, _ = load_and_preprocess_images_square(image_path_list1, img_load_resolution)
        images1 = images1.to(device)

        extrinsic0, intrinsic0, depth_map0, depth_conf0, pts0, pts_conf0 = run_VGGT(model, images0, dtype, vggt_fixed_resolution)
        extrinsic1, intrinsic1, depth_map1, depth_conf1, pts1, pts_conf1 = run_VGGT(model, images1, dtype, vggt_fixed_resolution)
        # crop the RGB image and depth image
        target_width, target_height = 512, 384
        depth_map_cropped0, depth_conf_cropped0, intrinsic_cropped0, pts_cropped0, pts_conf_cropped0 = crop_depth_maps(
            depth_map0, depth_conf0, intrinsic0, target_width, target_height, pts=pts0, pts_conf=pts_conf0
        )
        depth_map_cropped1, depth_conf_cropped1, intrinsic_cropped1, pts_cropped1, pts_conf_cropped1 = crop_depth_maps(
            depth_map1, depth_conf1, intrinsic1, target_width, target_height, pts=pts1, pts_conf=pts_conf1
        )
        # (N,H,W,3)
        # points_3d0 = unproject_depth_map_to_point_map(depth_map_cropped0, extrinsic0, intrinsic_cropped0)
        # points_3d1 = unproject_depth_map_to_point_map(depth_map_cropped1, extrinsic1, intrinsic_cropped1)
        points_3d0 = pts_cropped0
        points_3d1 = pts_cropped1
        pred_conf0 = pts_conf_cropped0
        pred_conf1 = pts_conf_cropped1
        """
        if pad_h or pad_w:
            H_pad, W_pad = target_h + pad_h, target_w + pad_w
            t, l, b, r = pad_t, pad_l, pad_t + target_h, pad_l + target_w
            output["view1"]["img"] = output["view1"]["img"][:, :, t:b, l:r].contiguous()
            output["view2"]["img"] = output["view2"]["img"][:, :, t:b, l:r].contiguous()
            output["pred1"]["conf"] = output["pred1"]["conf"][:, t:b, l:r].contiguous()
            output["pred2"]["conf"] = output["pred2"]["conf"][:, t:b, l:r].contiguous()
            output["pred1"]["pts3d"] = output["pred1"]["pts3d"][:, t:b, l:r, :].contiguous()
            output["pred2"]["pts3d_in_other_view"] = output["pred2"]["pts3d_in_other_view"][:, t:b, l:r, :].contiguous()
            output["view1"]["true_shape"] = output["view2"]["true_shape"] = np.int32([[target_h, target_w]])
        """
        # construct output!
        points_3d0 = torch.tensor(points_3d0)
        points_3d1 = torch.tensor(points_3d1)
        pred_conf0 = torch.tensor(pred_conf0)
        pred_conf1 = torch.tensor(pred_conf1)
        output = {}
        # view1
        view1 = {}; view2 = {}
        fake_img = torch.full((2, 3, target_height, target_width), -1)
        true_shape = torch.tensor([[target_height, target_width],[target_height, target_width]])
        idx0 = [0,1]; instance0 = ['0','1']
        idx1 = [1,0]; instance1 = ['1','0']
        pred1 = {}; pred2 = {}
        # 0 means the main coordinate
        pts3d = torch.stack((points_3d0[0], points_3d1[0]), dim=0)
        conf0 = torch.stack((pred_conf0[0], pred_conf1[0]), dim=0)
        # 1 means in the other view
        pts3d_in_other_view = torch.stack((points_3d0[1], points_3d1[1]), dim=0)
        conf1 = torch.stack((pred_conf0[1], pred_conf1[1]), dim=0)
        view1['img'] = fake_img
        view1['true_shape'] = true_shape
        view1['idx'] = idx0
        view1['instance'] = instance0
        view2['img'] = fake_img
        view2['true_shape'] = true_shape
        view2['idx'] = idx1
        view2['instance'] = instance1
        pred1['pts3d'] = pts3d
        pred1['conf'] = conf0
        pred2['pts3d_in_other_view'] = pts3d_in_other_view
        pred2['conf'] = conf1
        output['view1'] = view1
        output['view2'] = view2
        output['pred1'] = pred1
        output['pred2'] = pred2

        # TODO: why the confidence is so small
        scene = global_aligner(output, device=device, verbose=not silent, optimize_pp=True, min_conf_thr=1.1)
        # scale = target_w / orig_w if target_w == 512 else target_h / orig_h
        scale=1
        frame_ext = extrinsics_per_frame[:, frame_idx, :, :]
        scene.preset_focal(known_focals.clone() * scale)
        scene.preset_principal_point(known_pp.clone() * scale)
        scene.preset_pose(frame_ext.inverse())
        scene.im_pp.requires_grad_(True)

        init = 'known_poses' if use_known_poses_for_pairwise_pose_init else 'mst'
        try:
            loss = scene.compute_global_alignment(init=init, niter=ga_niter, schedule=ga_schedule, lr=ga_lr)
        except Exception:
            init = 'mst' if init == 'known_poses' else 'known_poses'
            print(f"Retrying with init={init}")
            loss = scene.compute_global_alignment(init=init, niter=ga_niter, schedule=ga_schedule, lr=ga_lr)

        print(f"Loss: {loss}")

        export_scene(output_path / f"3d_model__{frame_idx:05d}", silent, scene, min_conf_thr,
                    mask_sky, clean_depth, None, dump_exhaustive_data, save_ply, save_png_viz,
                    save_rerun_viz, rerun_radii, frame_idx, camera_names)


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--scene_path', required=True)
    p.add_argument('--intrinsics', type=float, nargs='+', default=None,
                   help='Optional: fx fy cx cy per camera. If not provided, reads from intrinsics/*.txt')
    p.add_argument('--model_path', default='weights/vggt-1b')
    p.add_argument('--output_dir', default=None)
    p.add_argument('--frame_selection', type=int, nargs='+', default=None)
    p.add_argument('--skip_existing', action='store_true', default=True)
    p.add_argument('--save_rerun_viz', action='store_true')
    p.add_argument('--save_ply', action='store_true')
    p.add_argument('--save_png_viz', action='store_true')
    p.add_argument('--rerun_radii', type=float, default=0.002)
    args = p.parse_args()

    scene = Path(args.scene_path)
    if not scene.exists():
        sys.exit(f"Not found: {scene}")

    intrinsics_dict = None
    if args.intrinsics is not None:
        if len(args.intrinsics) % 4:
            sys.exit("Intrinsics must be fx fy cx cy per camera")

        cams = sorted([d.name for d in scene.iterdir()
                      if d.is_dir() and d.name.startswith('cam') and not d.name.endswith('_depth')])
        if len(cams) != len(args.intrinsics) // 4:
            sys.exit(f"Intrinsics for {len(args.intrinsics)//4} cams, found {len(cams)}: {cams}")

        intrinsics_dict = {cam: args.intrinsics[i*4:(i+1)*4] for i, cam in enumerate(cams)}

    data = load_multicam_dataset(scene, intrinsics_dict)

    # TODO: modify the output directory
    out = scene / "droid_poses" if args.output_dir is None else Path(args.output_dir)

    run_duster(data['image_paths'], out, data['fx'], data['fy'], data['cx'], data['cy'],
               data['extrinsics'], model_name_or_path=args.model_path, silent=False,
               dump_exhaustive_data=False, save_ply=args.save_ply, save_png_viz=args.save_png_viz,
               skip_if_output_already_exists=args.skip_existing, save_rerun_viz=args.save_rerun_viz,
               rerun_radii=args.rerun_radii, frame_selection=args.frame_selection,
               camera_names=data['camera_names'])

    print(f"\nDone: {out}")
