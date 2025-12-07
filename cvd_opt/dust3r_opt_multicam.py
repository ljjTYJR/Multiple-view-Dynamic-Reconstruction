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

torch.backends.cuda.matmul.allow_tf32 = True


def seed_all(seed):
    random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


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


def load_multicam_dataset(scene_path, method_name='droid_poses', intrinsics_dict=None):
    """Load multi-camera dataset: cam_*/*.jpg + {method_name}/*.txt + intrinsics/*.txt

    Args:
        scene_path: Path to scene directory
        method_name: Name of pose directory (e.g., 'droid_poses', 'megasam_poses')
        intrinsics_dict: Optional dict of camera intrinsics
    """
    scene_path = Path(scene_path)
    cam_dirs = sorted([d for d in scene_path.iterdir()
                      if d.is_dir() and d.name.startswith('cam') and not d.name.endswith('_depth')])
    if not cam_dirs:
        raise ValueError(f"No cam_* dirs in {scene_path}")

    camera_names = [d.name for d in cam_dirs]
    n_cameras = len(camera_names)
    all_images, all_poses = [], []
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
        pose_file = scene_path / method_name / f"{cam_name}_opt_poses.txt"
        if not pose_file.exists():
            raise FileNotFoundError(f"Missing {pose_file}")

        img_files = sorted(cam_dir.glob("*.jpg")) or sorted(cam_dir.glob("*.png"))
        if not img_files:
            raise ValueError(f"No images in {cam_dir}")

        imgs = np.array([cv2.cvtColor(cv2.imread(str(f)), cv2.COLOR_BGR2RGB) for f in img_files])
        curr_n, curr_H, curr_W, _ = imgs.shape

        if n_frames is None:
            n_frames, H, W = curr_n, curr_H, curr_W
        else:
            if curr_n != n_frames:
                n_frames = min(n_frames, curr_n)
                imgs = imgs[:n_frames]
            if curr_H != H or curr_W != W:
                raise ValueError(f"{cam_name}: resolution mismatch ({curr_H}x{curr_W} vs {H}x{W})")

        all_images.append(imgs)

        poses_c2w = load_tum_poses(pose_file)
        if len(poses_c2w) < n_frames:
            pad = np.tile(np.eye(4), (n_frames - len(poses_c2w), 1, 1))
            poses_c2w = np.concatenate([poses_c2w, pad])
        poses_w2c = np.linalg.inv(poses_c2w[:n_frames])
        all_poses.append(poses_w2c)

    all_images = [img[:n_frames] for img in all_images]
    all_poses = [p[:n_frames] for p in all_poses]

    images_tensor = torch.from_numpy(np.stack(all_images)).permute(0, 1, 4, 2, 3).to(torch.uint8)
    extrinsics_tensor = torch.from_numpy(np.stack(all_poses)).float()

    return {
        'images_tensor': images_tensor,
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
            fx, fy = scene.get_focals().cpu().numpy()
            fx = fx.item()
            fy = fy.item()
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


def run_duster(images_tensor, output_path, fx, fy, cx, cy, extrinsics,
               model_name_or_path="weights/DUSt3R_ViTLarge_BaseDecoder_512_dpt.pth",
               device=torch.device('cuda' if torch.cuda.is_available() else 'cpu'),
               image_size=512, skip_if_output_already_exists=False, silent=False,
               dump_exhaustive_data=False, save_ply=False, save_png_viz=False,
               save_rerun_viz=False, rerun_radii=0.01, frame_selection=None,
               ga_lr=0.01, ga_schedule='linear', scenegraph_type="complete",
               use_known_poses_for_pairwise_pose_init=False, ga_niter=300,
               min_conf_thr=20, mask_sky=False, clean_depth=False, camera_names=None):

    seed_all(72)
    output_path = Path(output_path)
    output_path.mkdir(exist_ok=True, parents=True)

    model = AsymmetricCroCo3DStereo.from_pretrained(model_name_or_path).to(device)
    n_views, n_frames, _, orig_h, orig_w = images_tensor.shape

    images_all, target_w, target_h = [], None, None
    for frame_idx in range(n_frames):
        imgs, shapes = load_tensor_images([images_tensor[v, frame_idx] for v in range(n_views)],
                                          image_size, verbose=not silent)
        if target_w is None:
            target_w, target_h = shapes[2], shapes[3]
        images_all.append(imgs)

    assert len(fx) == len(fy) == len(cx) == len(cy) == n_views

    if extrinsics.ndim == 3:
        extrinsics_per_frame = extrinsics.unsqueeze(1).expand(-1, n_frames, -1, -1)
    elif extrinsics.ndim == 4:
        extrinsics_per_frame = extrinsics
    else:
        raise ValueError(f"Bad extrinsics shape: {extrinsics.shape}")

    known_focals = torch.stack([fx, fy], dim=-1)
    known_pp = torch.stack([cx, cy], dim=-1)

    patch_h, patch_w = model.patch_embed.patch_size
    pad_h = (patch_h - (target_h % patch_h)) % patch_h
    pad_w = (patch_w - (target_w % patch_w)) % patch_w
    pad_t, pad_l = pad_h // 2, pad_w // 2
    pad_b, pad_r = pad_h - pad_t, pad_w - pad_l

    if pad_h or pad_w:
        for frame_imgs in images_all:
            for im in frame_imgs:
                im["img"] = F.pad(im["img"], (pad_l, pad_r, pad_t, pad_b), mode="replicate")
                im["true_shape"] = np.int32([[target_h + pad_h, target_w + pad_w]])
        known_pp = known_pp.clone()
        known_pp[..., 0] += pad_l
        known_pp[..., 1] += pad_t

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

        images = images_all[frame_idx]

        feats = []
        for v in range(n_views):
            with torch.no_grad():
                feat, _, _ = model._encode_image(images[v]["img"].to(device), images[v]["true_shape"])
                feats.append(feat)
        feats = torch.concat(feats).detach().cpu().numpy()

        pairs = make_pairs(images, scene_graph=scenegraph_type, prefilter=None, symmetrize=True)
        output = inference(pairs, model, device, batch_size=1, verbose=not silent)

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

        scene = global_aligner(output, device=device, verbose=not silent, optimize_pp=True)
        scale = target_w / orig_w if target_w == 512 else target_h / orig_h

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
                    mask_sky, clean_depth, feats, dump_exhaustive_data, save_ply, save_png_viz,
                    save_rerun_viz, rerun_radii, frame_idx, camera_names)


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--scene_path', required=True, help='Path to scene directory')
    p.add_argument('--method_name', type=str, default='droid_poses',
                   help='Pose directory name (e.g., droid_poses, megasam_poses). Default: droid_poses')
    p.add_argument('--intrinsics', type=float, nargs='+', default=None,
                   help='Optional: fx fy cx cy per camera. If not provided, reads from intrinsics/*.txt')
    p.add_argument('--model_path', default='weights/DUSt3R_ViTLarge_BaseDecoder_512_dpt.pth')
    p.add_argument('--output_dir', default=None,
                   help='Output directory. Default: {scene_path}/{method_name}')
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

    data = load_multicam_dataset(scene, method_name=args.method_name, intrinsics_dict=intrinsics_dict)

    # Output to {scene_path}/{method_name} by default, or use specified output_dir
    out = scene / args.method_name if args.output_dir is None else Path(args.output_dir)

    run_duster(data['images_tensor'], out, data['fx'], data['fy'], data['cx'], data['cy'],
               data['extrinsics'], model_name_or_path=args.model_path, silent=False,
               dump_exhaustive_data=False, save_ply=args.save_ply, save_png_viz=args.save_png_viz,
               skip_if_output_already_exists=args.skip_existing, save_rerun_viz=args.save_rerun_viz,
               rerun_radii=args.rerun_radii, frame_selection=args.frame_selection,
               camera_names=data['camera_names'])

    print(f"\nDone: {out}")
