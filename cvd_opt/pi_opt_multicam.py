#!/usr/bin/env python3
"""PI model optimization for multi-camera video datasets with DUSt3R-style global alignment"""

import argparse
import os
import random
import sys
from copy import deepcopy
from pathlib import Path

import cv2
import matplotlib.pyplot as plt
import numpy as np
import open3d as o3d
import rerun as rr
import torch
import torch.nn.functional as F
import trimesh
from PIL import Image
from scipy.spatial.transform import Rotation

# Add submodule paths
_DUST3R = Path(__file__).resolve().parent.parent / "submodules" / "dust3r"
if _DUST3R.exists():
    sys.path.insert(0, str(_DUST3R))

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "droid_slam"))

from pi import PiModel
from dust3r.cloud_opt import PointCloudOptimizer
from dust3r.image_pairs import make_pairs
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


def _load_intrinsics(scene_path, camera_names):
    """Load camera intrinsics from scene directory."""
    intrinsics_dir = scene_path / "intrinsics"
    if not intrinsics_dir.exists():
        raise ValueError(f"No intrinsics directory: {intrinsics_dir}")

    intrinsics = {}
    for cam_name in camera_names:
        intrinsic_file = intrinsics_dir / f"{cam_name}_intrinsics.txt"
        if not intrinsic_file.exists():
            raise FileNotFoundError(f"Missing: {intrinsic_file}")

        with open(intrinsic_file) as f:
            params = list(map(float, f.read().strip().split()))
            if len(params) != 4:
                raise ValueError(f"Expected 4 intrinsic values, got {len(params)} in {intrinsic_file}")
            intrinsics[cam_name] = params

    return intrinsics


def load_multicam_dataset(scene_path, method_name='droid_poses', intrinsics_dict=None):
    """Load multi-camera dataset: images, poses, and intrinsics."""
    scene_path = Path(scene_path)
    cam_dirs = sorted([d for d in scene_path.iterdir()
                      if d.is_dir() and d.name.startswith('cam') and not d.name.endswith('_depth')])
    if not cam_dirs:
        raise ValueError(f"No cam_* directories in {scene_path}")

    camera_names = [d.name for d in cam_dirs]

    if intrinsics_dict is None:
        intrinsics_dict = _load_intrinsics(scene_path, camera_names)

    all_images, all_poses = [], []
    fx_list, fy_list, cx_list, cy_list = [], [], [], []
    n_frames = H = W = None

    for cam_name in camera_names:
        if cam_name not in intrinsics_dict:
            raise ValueError(f"Missing intrinsics for {cam_name}")

        fx, fy, cx, cy = intrinsics_dict[cam_name]
        fx_list.append(fx)
        fy_list.append(fy)
        cx_list.append(cx)
        cy_list.append(cy)

        cam_dir = scene_path / cam_name
        pose_file = scene_path / method_name / f"{cam_name}_opt_poses.txt"
        if not pose_file.exists():
            raise FileNotFoundError(f"Missing: {pose_file}")

        img_files = sorted(cam_dir.glob("*.jpg")) or sorted(cam_dir.glob("*.png"))
        if not img_files:
            raise ValueError(f"No images in {cam_dir}")

        imgs = np.array([cv2.cvtColor(cv2.imread(str(f)), cv2.COLOR_BGR2RGB) for f in img_files])
        curr_n, curr_H, curr_W, _ = imgs.shape

        if n_frames is None:
            n_frames, H, W = curr_n, curr_H, curr_W
        elif curr_H != H or curr_W != W:
            raise ValueError(f"{cam_name}: resolution mismatch ({curr_H}x{curr_W} vs {H}x{W})")

        if curr_n != n_frames:
            n_frames = min(n_frames, curr_n)
            imgs = imgs[:n_frames]

        all_images.append(imgs)

        poses_c2w = load_tum_poses(pose_file)
        if len(poses_c2w) < n_frames:
            pad = np.tile(np.eye(4), (n_frames - len(poses_c2w), 1, 1))
            poses_c2w = np.concatenate([poses_c2w, pad])
        all_poses.append(np.linalg.inv(poses_c2w[:n_frames])) # world-to-camera

    # Ensure all cameras have same number of frames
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


def load_tensor_images(tensors):
    """Convert tensor images to DUSt3R-compatible format."""
    tensors = torch.stack(tensors, dim=0) / 255.0
    return tensors


def _transform_points_to_view1(pts3d_2, pose1_c2w, pose2_c2w, device):
    """Transform 3D points from view2's camera coords to view1's camera coords."""
    H, W = pts3d_2.shape[:2]
    pts3d_2_flat = pts3d_2.reshape(-1, 3)
    pts3d_2_hom = torch.cat([pts3d_2_flat, torch.ones(H * W, 1, device=device)], dim=1)

    # Transform: cam2 -> world -> cam1
    pose1_w2c = torch.inverse(pose1_c2w)
    pts3d_in_view1 = (pose1_w2c @ pose2_c2w @ pts3d_2_hom.T).T[:, :3]
    return pts3d_in_view1.reshape(H, W, 3)


def visualize_depth_as_pointcloud(depths, images, fx, fy, cx, cy, camera_poses=None, max_depth=10.0):
    """Visualize depth maps as point clouds."""
    pcds = []
    for i in range(len(depths)):
        depth = depths[i].cpu().numpy() if torch.is_tensor(depths[i]) else depths[i]
        img = images[i].cpu().numpy() if torch.is_tensor(images[i]) else images[i]
        if img.shape[0] == 3:
            img = img.transpose(1, 2, 0)
        if img.max() > 1.0:
            img /= 255.0

        h, w = depth.shape
        fx_val = fx[i].item() if torch.is_tensor(fx) else fx[i]
        fy_val = fy[i].item() if torch.is_tensor(fy) else fy[i]
        cx_val = cx[i].item() if torch.is_tensor(cx) else cx[i]
        cy_val = cy[i].item() if torch.is_tensor(cy) else cy[i]

        u, v = np.meshgrid(np.arange(w), np.arange(h))
        x = (u - cx_val) * depth / fx_val
        y = (v - cy_val) * depth / fy_val
        pts = np.stack([x, y, depth], axis=-1)

        mask = (depth > 0) & (depth < max_depth)
        pts_valid = pts[mask]
        colors_valid = img[mask]

        pcd = o3d.geometry.PointCloud()
        pcd.points = o3d.utility.Vector3dVector(pts_valid)
        pcd.colors = o3d.utility.Vector3dVector(colors_valid)

        if camera_poses is not None:
            pose = camera_poses[i].cpu().numpy() if torch.is_tensor(camera_poses[i]) else camera_poses[i]
            pcd.transform(pose)

        pcds.append(pcd)

    merged = o3d.geometry.PointCloud()
    for pcd in pcds:
        merged += pcd

    frame = o3d.geometry.TriangleMesh.create_coordinate_frame(size=0.5)
    o3d.visualization.draw_geometries([merged, frame], window_name="Depth Visualization",
                                       width=1280, height=720)


def global_aligner(output, device, **kw):
    v1, v2, p1, p2 = [output[k] for k in 'view1 view2 pred1 pred2'.split()]
    return PointCloudOptimizer(v1, v2, p1, p2, **kw).to(device)


def run_pi_optimizer(images_tensor, output_path, fx, fy, cx, cy, extrinsics,
                     pi_ckpt=None, device=torch.device('cuda' if torch.cuda.is_available() else 'cpu'),
                     image_size=512, skip_if_output_already_exists=False, silent=False,
                     dump_exhaustive_data=False, save_ply=False, save_png_viz=False,
                     save_rerun_viz=False, rerun_radii=0.01, frame_selection=None,
                     ga_lr=0.01, ga_schedule='linear', scenegraph_type="complete",
                     use_known_poses_for_pairwise_pose_init=False, ga_niter=300,
                     min_conf_thr=20, mask_sky=False, clean_depth=False, camera_names=None):
    """Run PI model + DUSt3R global alignment on multi-camera dataset."""
    seed_all(72)
    output_path = Path(output_path)
    output_path.mkdir(exist_ok=True, parents=True)

    pi_model = PiModel(ckpt=pi_ckpt, device=device)
    n_views, n_frames, _, orig_h, orig_w = images_tensor.shape

    # Preprocess images
    images_all = []
    images_raw = {}
    target_w = target_h = None

    for frame_idx in range(n_frames):
        frame_tensors = [images_tensor[v, frame_idx] for v in range(n_views)]
        images_raw[frame_idx] = torch.stack(frame_tensors).float() / 255.0

    # Setup intrinsics and extrinsics
    assert len(fx) == len(fy) == len(cx) == len(cy) == n_views

    if extrinsics.ndim == 3:
        extrinsics_per_frame = extrinsics.unsqueeze(1).expand(-1, n_frames, -1, -1)
    elif extrinsics.ndim == 4:
        extrinsics_per_frame = extrinsics
    else:
        raise ValueError(f"Invalid extrinsics shape: {extrinsics.shape}")

    known_focals = torch.stack([fx, fy], dim=-1)
    known_pp = torch.stack([cx, cy], dim=-1)

    if frame_selection is None:
        frame_selection = range(n_frames)

    # Process each frame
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

        # images_dict = {i: images_raw[frame_idx][i] for i in range(n_views)}
        image_inputs0 = images_raw[frame_idx]
        # switch the image index order
        image_inputs1 = torch.roll(image_inputs0, shifts=-1, dims=0)
        res0 = pi_model(image_inputs0)
        res1 = pi_model(image_inputs1)
        camera_poses0, depths0, poinsts0, confs0 = res0['camera_poses'], res0['depth'],res0['points'], res0['conf']
        camera_poses1, depths1, poinsts1, confs1 = res1['camera_poses'], res1['depth'], res1['points'], res1['conf']

        # resize depths to image shape
        depths0 = F.interpolate(depths0.unsqueeze(1), size=(orig_h, orig_w), mode='bilinear', align_corners=False).squeeze(1)
        depths1 = F.interpolate(depths1.unsqueeze(1), size=(orig_h, orig_w), mode='bilinear', align_corners=False).squeeze(1)

        # Visualize depths0 as point cloud
        # visualize_depth_as_pointcloud(
        #     depths=depths0,
        #     images=image_inputs0,
        #     fx=fx,
        #     fy=fy,
        #     cx=cx,
        #     cy=cy,
        #     camera_poses=camera_poses0,
        #     max_depth=10.0
        # )

        # Global alignment optimization
        scene = global_aligner(output, device=device, verbose=not silent, optimize_pp=True)

        scale=1
        frame_ext = extrinsics_per_frame[:, frame_idx, :, :]
        scene.preset_focal(known_focals.clone() * scale)
        scene.preset_principal_point(known_pp.clone() * scale)
        scene.preset_pose(frame_ext.inverse())
        scene.im_pp.requires_grad_(True)

        # Run optimization with fallback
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
    p.add_argument('--scene_path', required=True, help='Path to scene directory')
    p.add_argument('--method_name', type=str, default='droid_poses',
                   help='Pose directory name (e.g., droid_poses, megasam_poses). Default: droid_poses')
    p.add_argument('--intrinsics', type=float, nargs='+', default=None,
                   help='Optional: fx fy cx cy per camera. If not provided, reads from intrinsics/*.txt')
    p.add_argument('--pi_ckpt', default=None, help='Path to PI model checkpoint (None = use pretrained)')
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

    run_pi_optimizer(data['images_tensor'], out, data['fx'], data['fy'], data['cx'], data['cy'],
                     data['extrinsics'], pi_ckpt=args.pi_ckpt, silent=False,
                     dump_exhaustive_data=False, save_ply=args.save_ply, save_png_viz=args.save_png_viz,
                     skip_if_output_already_exists=args.skip_existing, save_rerun_viz=args.save_rerun_viz,
                     rerun_radii=args.rerun_radii, frame_selection=args.frame_selection,
                     camera_names=data['camera_names'])

    print(f"\nDone: {out}")
