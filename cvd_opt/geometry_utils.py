# Copyright 2025 DeepMind Technologies Limited
# Licensed under the Apache License, Version 2.0

"""Geometry utilities for depth estimation and 3D reconstruction."""

import kornia
import numpy as np
import torch
import torch.nn.functional as F
from torch import Tensor, jit, nn


@torch.jit.script
def to_homogeneous(input_tensor: Tensor, dim: int = 0) -> Tensor:
    """Convert tensor to homogeneous coordinates by appending ones along specified dimension."""
    ones = torch.ones_like(input_tensor.select(dim, 0).unsqueeze(dim))
    output = torch.cat([input_tensor, ones], dim=dim)
    return output


class BackprojectDepth(nn.Module):
    """
    Backproject 2D image pixels to 3D camera space using depth.

    Converts 2D pixel coordinates to 3D points in camera space using depth values
    and inverse camera intrinsics. Output is in homogeneous coordinates.
    """

    def __init__(self, height: int, width: int):
        super().__init__()
        self.height = height
        self.width = width

        # Create pixel coordinate grid (centered at pixel centers)
        xx, yy = torch.meshgrid(
            torch.arange(self.width),
            torch.arange(self.height),
            indexing="xy",
        )
        pix_coords_2hw = torch.stack((xx, yy), axis=0) + 0.5

        # Convert to homogeneous coordinates and flatten
        pix_coords_13N = (
            to_homogeneous(pix_coords_2hw, dim=0).flatten(1).unsqueeze(0)
        )

        # Register as buffer for automatic GPU placement
        self.register_buffer("pix_coords_13N", pix_coords_13N)

    def forward(self, depth_b1hw: Tensor, invK_b44: Tensor) -> Tensor:
        """
        Backproject pixels to 3D camera space.

        Args:
            depth_b1hw: Depth map [B, 1, H, W]
            invK_b44: Inverse camera intrinsics [B, 4, 4]

        Returns:
            cam_points_b4N: 3D points in homogeneous coordinates [B, 4, N]
        """
        cam_points_b3N = torch.matmul(
            invK_b44[:, :3, :3], self.pix_coords_13N.float().cuda()
        )
        cam_points_b3N = depth_b1hw.flatten(start_dim=2) * cam_points_b3N
        cam_points_b4N = to_homogeneous(cam_points_b3N, dim=1)
        return cam_points_b4N


class Project3D(jit.ScriptModule):
    """Project 3D world points to 2D image coordinates."""

    def __init__(self, eps: float = 1e-8):
        super().__init__()
        self.register_buffer("eps", torch.tensor(eps).view(1, 1, 1))

    @jit.script_method
    def forward(
        self, points_b4N: Tensor, K_b44: Tensor, cam_T_world_b44: Tensor
    ) -> Tensor:
        """
        Project 3D world points to 2D image space.

        Args:
            points_b4N: 3D points in homogeneous coordinates [B, 4, N]
            K_b44: Camera intrinsics matrix [B, 4, 4]
            cam_T_world_b44: World-to-camera transformation [B, 4, 4]

        Returns:
            Tensor: 2D pixel coordinates and depth [B, 3, N] where last channel is depth
        """
        P_b44 = K_b44 @ cam_T_world_b44
        cam_points_b3N = P_b44[:, :3] @ points_b4N

        # Convert from homogeneous coordinates (following Kornia convention)
        mask = torch.abs(cam_points_b3N[:, 2:]) > self.eps
        depth_b1N = cam_points_b3N[:, 2:] + self.eps
        scale = torch.where(
            mask, 1.0 / depth_b1N, torch.tensor(1.0, device=depth_b1N.device)
        )

        pix_coords_b2N = cam_points_b3N[:, :2] * scale
        return torch.cat([pix_coords_b2N, depth_b1N], dim=1)


class NormalGenerator(nn.Module):
    """
    Estimate surface normals from depth maps.

    Computes per-pixel surface normals by backprojecting depth to 3D,
    computing spatial gradients, and taking the cross product.
    """

    def __init__(
        self,
        height: int,
        width: int,
        smoothing_kernel_size: int = 5,
        smoothing_kernel_std: float = 2.0,
    ):
        super().__init__()
        self.height = height
        self.width = width
        self.backproject = BackprojectDepth(self.height, self.width)
        self.kernel_size = smoothing_kernel_size
        self.std = smoothing_kernel_std

    def forward(self, depth_b1hw: Tensor, invK_b44: Tensor) -> Tensor:
        """
        Estimate surface normals from depth map.

        Pipeline:
        1. Smooth depth with Gaussian blur
        2. Backproject to 3D camera space
        3. Compute spatial gradients
        4. Compute normal via cross product of gradients

        Args:
            depth_b1hw: Depth map [B, 1, H, W]
            invK_b44: Inverse camera intrinsics [B, 4, 4]

        Returns:
            Normals [B, 3, H, W] - unit vectors perpendicular to surface
        """
        depth_smooth_b1hw = kornia.filters.gaussian_blur2d(
            depth_b1hw,
            (self.kernel_size, self.kernel_size),
            (self.std, self.std),
        )
        cam_points_b4N = self.backproject(depth_smooth_b1hw, invK_b44)
        cam_points_b3hw = cam_points_b4N[:, :3].view(-1, 3, self.height, self.width)

        gradients_b32hw = kornia.filters.spatial_gradient(cam_points_b3hw)

        return F.normalize(
            torch.cross(
                gradients_b32hw[:, :, 0],
                gradients_b32hw[:, :, 1],
                dim=1,
            ),
            dim=1,
        )


def get_camera_rays(
    world_T_cam_b44,
    world_points_b3N,
    in_camera_frame,
    cam_T_world_b44=None,
    eps=1e-4,
):
    """
    Compute normalized camera rays from camera to 3D points.

    Args:
        world_T_cam_b44: Camera-to-world transformation [B, 4, 4]
        world_points_b3N: 3D points in world space [B, 3, N]
        in_camera_frame: If True, return rays in camera frame; otherwise world frame
        cam_T_world_b44: World-to-camera transformation [B, 4, 4] (required if in_camera_frame)
        eps: Small epsilon value (unused, kept for API compatibility)

    Returns:
        rays_b3N: Normalized ray directions [B, 3, N]
    """
    del eps
    if in_camera_frame:
        batch_size = world_points_b3N.shape[0]
        num_points = world_points_b3N.shape[2]
        world_points_b4N = torch.cat(
            [
                world_points_b3N,
                torch.ones(batch_size, 1, num_points).to(world_points_b3N.device),
            ],
            1,
        )
        camera_points_b3N = torch.matmul(cam_T_world_b44[:, :3, :4], world_points_b4N)
        rays_b3N = camera_points_b3N
    else:
        rays_b3N = world_points_b3N - world_T_cam_b44[:, 0:3, 3][:, :, None].expand(
            world_points_b3N.shape
        )

    rays_b3N = torch.nn.functional.normalize(rays_b3N, dim=1)
    return rays_b3N


def pose_distance(pose_b44):
    """
    Compute pose distance metric (DVMVS-style).

    Combines rotation and translation distances into a single metric.

    Args:
        pose_b44: Pose transformation matrix [B, 4, 4]

    Returns:
        Tuple of (combined_measure, R_measure, t_measure):
        - combined_measure: Combined rotation + translation distance
        - R_measure: Rotation-only distance
        - t_measure: Translation-only distance (Euclidean norm)
    """
    R = pose_b44[:, :3, :3]
    t = pose_b44[:, :3, 3]
    R_trace = R.diagonal(offset=0, dim1=-1, dim2=-2).sum(-1)
    R_measure = torch.sqrt(
        2 * (1 - torch.minimum(torch.ones_like(R_trace) * 3.0, R_trace) / 3)
    )
    t_measure = torch.norm(t, dim=1)
    combined_measure = torch.sqrt(t_measure**2 + R_measure**2)
    return combined_measure, R_measure, t_measure


def qvec2rotmat(qvec):
    """
    Convert quaternion to 3x3 rotation matrix.

    Args:
        qvec: Quaternion [qw, qx, qy, qz] or [w, x, y, z]

    Returns:
        3x3 rotation matrix
    """
    return np.array([
        [
            1 - 2 * qvec[2] ** 2 - 2 * qvec[3] ** 2,
            2 * qvec[1] * qvec[2] - 2 * qvec[0] * qvec[3],
            2 * qvec[3] * qvec[1] + 2 * qvec[0] * qvec[2],
        ],
        [
            2 * qvec[1] * qvec[2] + 2 * qvec[0] * qvec[3],
            1 - 2 * qvec[1] ** 2 - 2 * qvec[3] ** 2,
            2 * qvec[2] * qvec[3] - 2 * qvec[0] * qvec[1],
        ],
        [
            2 * qvec[3] * qvec[1] - 2 * qvec[0] * qvec[2],
            2 * qvec[2] * qvec[3] + 2 * qvec[0] * qvec[1],
            1 - 2 * qvec[1] ** 2 - 2 * qvec[2] ** 2,
        ],
    ])


def rotx(t):
    """
    Create 3D rotation matrix about the x-axis.

    Args:
        t: Rotation angle in radians

    Returns:
        3x3 rotation matrix
    """
    c = np.cos(t)
    s = np.sin(t)
    return np.array([[1, 0, 0], [0, c, -s], [0, s, c]])


def roty(t):
    """
    Create 3D rotation matrix about the y-axis.

    Args:
        t: Rotation angle in radians

    Returns:
        3x3 rotation matrix
    """
    c = np.cos(t)
    s = np.sin(t)
    return np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]])


def rotz(t):
    """
    Create 3D rotation matrix about the z-axis.

    Args:
        t: Rotation angle in radians

    Returns:
        3x3 rotation matrix
    """
    c = np.cos(t)
    s = np.sin(t)
    return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])
