"""
Use PI model to predict camera poses + depth directly.
"""

import torch
import torch.nn.functional as F
import sys
import numpy as np

sys.path.append('submodules/Pi3')
from pi3.models.pi3 import Pi3
from pi3.utils.geometry import depth_edge

try:
    import open3d as o3d
    import matplotlib.pyplot as plt
    HAS_OPEN3D = True
except ImportError:
    HAS_OPEN3D = False


class PiModel:
    """Wrapper for Pi3 model to predict camera poses and depth."""

    def __init__(self, ckpt=None, device='cuda'):
        self.device = torch.device(device)
        self.model = self._load_model(ckpt)

    def _load_model(self, ckpt):
        if ckpt:
            model = Pi3().to(self.device).eval()
            if ckpt.endswith('.safetensors'):
                from safetensors.torch import load_file
                weight = load_file(ckpt)
            else:
                weight = torch.load(ckpt, map_location=self.device, weights_only=False)
            model.load_state_dict(weight)
        else:
            model = Pi3.from_pretrained("yyfz233/Pi3").to(self.device).eval()
        return model

    def __call__(self, imgs, apply_mask=True):
        """
        Args:
            imgs: (N,3,H,W) in [0,1] RGB, or raw BGR [0,255]
            apply_mask: Compute confidence/edge masks

        Returns: dict with 'camera_poses' (N,4,4), 'depth' (N,H,W), 'local_points', 'points', 'conf', 'masks'
        """
        # Handle raw BGR images
        if imgs.max() > 1.0:
            imgs = imgs / 255.0
            imgs = imgs[:, [2, 1, 0]]  # BGR to RGB

        # Resize to patch size 14
        N, C, H, W = imgs.shape
        H_new, W_new = ((H // 14) + 1) * 14, ((W // 14) + 1) * 14
        if H != H_new or W != W_new:
            imgs = F.interpolate(imgs, size=(H_new, W_new), mode='bilinear', align_corners=False)

        if imgs.device != self.device:
            imgs = imgs.to(self.device)

        if imgs.ndim == 4:
            imgs = imgs[None]

        dtype = torch.bfloat16 if torch.cuda.get_device_capability()[0] >= 8 else torch.float16

        with torch.no_grad(), torch.amp.autocast('cuda', dtype=dtype):
            res = self.model(imgs)

        output = {
            'camera_poses': res['camera_poses'][0], #c2w
            'depth': res['local_points'][0, :, :, :, 2],
            'local_points': res['local_points'][0],
            'points': res['points'][0],
            'conf': res['conf'][0],
        }

        if apply_mask:
            masks = torch.sigmoid(res['conf'][..., 0]) > 0.1
            non_edge = ~depth_edge(res['local_points'][..., 2], rtol=0.03)
            output['masks'] = torch.logical_and(masks, non_edge)[0]

        return output

    @staticmethod
    def pose_mat_to_tum(poses):
        """
        Convert (N,4,4) pose matrices to TUM format.

        Args:
            poses: (N,4,4) camera-to-world transformation matrices

        Returns:
            (N,7) array: [tx, ty, tz, qx, qy, qz, qw]
        """
        from scipy.spatial.transform import Rotation

        if isinstance(poses, torch.Tensor):
            poses = poses.cpu().numpy()

        N = poses.shape[0]
        tum = np.zeros((N, 7))

        for i in range(N):
            # Translation
            tum[i, :3] = poses[i, :3, 3]
            # Rotation matrix to quaternion
            rot = Rotation.from_matrix(poses[i, :3, :3])
            tum[i, 3:] = rot.as_quat()  # [qx, qy, qz, qw]

        return torch.from_numpy(tum).cuda()

    @staticmethod
    def visualize_point_cloud(output, imgs=None, show_cameras=True, max_points=100_000, save_path=None):
        """Visualize global 3D point cloud with camera poses using Open3D."""
        if not HAS_OPEN3D:
            print("Open3D not installed. Install with: pip install open3d")
            return

        points = output['points'].cpu().numpy() if isinstance(output['points'], torch.Tensor) else output['points']
        N, H, W, _ = points.shape
        points = points.reshape(-1, 3)

        colors = None
        if imgs is not None:
            colors = imgs.cpu().numpy() if isinstance(imgs, torch.Tensor) else imgs
            colors = colors.transpose(0, 2, 3, 1) if colors.shape[1] == 3 else colors
            colors = colors.reshape(-1, 3)

        if 'masks' in output:
            masks = output['masks'].cpu().numpy() if isinstance(output['masks'], torch.Tensor) else output['masks']
            masks = masks.reshape(-1)
            points = points[masks]
            if colors is not None:
                colors = colors[masks]

        if max_points and points.shape[0] > max_points:
            idx = np.random.choice(points.shape[0], max_points, replace=False)
            points, colors = points[idx], colors[idx] if colors is not None else None

        pcd = o3d.geometry.PointCloud()
        pcd.points = o3d.utility.Vector3dVector(points)
        if colors is not None:
            pcd.colors = o3d.utility.Vector3dVector(colors)

        # geometries = [pcd, o3d.geometry.TriangleMesh.create_coordinate_frame(size=0.5)]
        geometries = [pcd]

        if show_cameras and 'camera_poses' in output:
            poses = output['camera_poses'].cpu().numpy() if isinstance(output['camera_poses'], torch.Tensor) else output['camera_poses']
            for i, pose in enumerate(poses):
                cam = o3d.geometry.LineSet.create_camera_visualization(W, H, np.eye(3), np.linalg.inv(pose), 0.2)
                cam.paint_uniform_color(plt.cm.jet(i / len(poses))[:3])
                # geometries.append(cam)

        if save_path:
            o3d.io.write_point_cloud(save_path, pcd)
            print(f"Point cloud saved to {save_path}")

        o3d.visualization.draw_geometries(geometries, window_name="PI3 Global Point Cloud",
                                          width=1920, height=1080, point_show_normal=False)

    def align_depths(self, pred_depths, mono_depths):
        """
        Align predicted depths to mono depths using scale and shift.

        Args:
            pred_depths: (N,H,W) predicted depths from PI model
            mono_depths: (N,H,W) mono depths from prior network
        Returns:
            scale, shift: alignment parameters
        """
        # resize the pred_depths to mono_depths
        pred_depths_resized = F.interpolate(pred_depths.unsqueeze(1), size=mono_depths.shape[1:], mode='nearest').squeeze(1)
        scales = []
        shifts = []
        # pred_depth = shift + scale * mono_depth
        for i in range(pred_depths_resized.shape[0]):
            pred_depth = pred_depths_resized[i]
            mono_depth = mono_depths[i]
            valid_mask = mono_depth > 0
            sky_ratio = torch.sum(mono_depth > 100.0) / (mono_depth.shape[0] * mono_depth.shape[1])
            if sky_ratio > 0.5:
                non_sky_mask = (mono_depth < 100.0) & valid_mask
            else:
                non_sky_mask = valid_mask
            mono_depth_ms = mono_depth[non_sky_mask] - torch.median(mono_depth[non_sky_mask])
            pred_depth_ms = pred_depth[non_sky_mask] - torch.median(pred_depth[non_sky_mask])
            scale = torch.median(pred_depth_ms / (mono_depth_ms + 1e-8))
            shift = torch.median(pred_depth[non_sky_mask] - scale * mono_depth[non_sky_mask])

            scales.append(scale.item())
            shifts.append(shift.item())

        scales = torch.tensor(scales)
        shifts = torch.tensor(shifts)
        ss_product = scales * shifts
        med_idx = torch.argmin(torch.abs(ss_product - torch.median(ss_product)))
        align_scale = scales[med_idx].item()
        align_shift = shifts[med_idx].item()

        return align_scale, align_shift, pred_depths_resized
