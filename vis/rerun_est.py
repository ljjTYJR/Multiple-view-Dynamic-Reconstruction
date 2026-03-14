"""Visualize estimated RGB-D data with DROID poses and DUSter depth using Rerun."""

from pathlib import Path
import numpy as np
import cv2
import rerun as rr
import tyro
from PIL import Image
from scipy.spatial.transform import Rotation
from tqdm.auto import tqdm


def load_trajectory(data_dir: Path, traj_id: int, pose_dir: str):
    """Load trajectory data. Returns (poses, intrinsics, rgb_files, depth_files, timestamps)."""
    traj_file = data_dir / pose_dir / f"cam{traj_id:02d}_poses.txt"
    intrinsics_file = data_dir / "intrinsics" / f"cam{traj_id:02d}_intrinsics.txt"
    rgb_dir = data_dir / f"cam{traj_id:02d}"
    depth_dir = data_dir / pose_dir / f"cam{traj_id:02d}_depth"
    print(f"  traj_file:      {traj_file}")
    print(f"  intrinsics:     {intrinsics_file}")
    print(f"  rgb_dir:        {rgb_dir}")
    print(f"  depth_dir:      {depth_dir}")

    if not (traj_file.exists() and intrinsics_file.exists() and rgb_dir.exists() and depth_dir.exists()):
        raise FileNotFoundError(f"Missing data for traj {traj_id} in {data_dir}")

    # Load poses: timestamp tx ty tz qx qy qz qw
    traj_data = np.loadtxt(traj_file, comments='#')
    timestamps = traj_data[:, 0]
    positions = traj_data[:, 1:4]
    quaternions = traj_data[:, 4:8]

    # Build c2w matrices
    n = len(positions)
    poses = np.zeros((n, 4, 4), dtype=np.float32)
    poses[:, :3, :3] = Rotation.from_quat(quaternions).as_matrix()
    poses[:, :3, 3] = positions
    poses[:, 3, 3] = 1.0

    # Load intrinsics: fx fy cx cy
    intrinsics = np.loadtxt(intrinsics_file)

    # Get file lists
    rgb_files = sorted(list(rgb_dir.glob("*.png")) + list(rgb_dir.glob("*.jpg")))
    depth_files = sorted(depth_dir.glob("*.npy"))

    if len(rgb_files) != len(depth_files) != len(poses):
        raise ValueError(f"Mismatch: {len(rgb_files)} RGB, {len(depth_files)} depth, {len(poses)} poses")

    w, h = Image.open(rgb_files[0]).size
    print(f"Traj {traj_id}: {len(rgb_files)} frames, {h}x{w}, intrinsics [{intrinsics[0]:.1f}, {intrinsics[1]:.1f}]")

    return poses, intrinsics, rgb_files, depth_files, timestamps, (h, w)


def clean_depth_edges(depth: np.ndarray, threshold: float = 0.5):
    """Remove unstable edge pixels from depth map."""
    grad_x = cv2.Sobel(depth, cv2.CV_32F, 1, 0, ksize=3)
    grad_y = cv2.Sobel(depth, cv2.CV_32F, 0, 1, ksize=3)
    gradient = np.sqrt(grad_x**2 + grad_y**2)

    edge_mask = gradient > threshold
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    edge_mask = cv2.dilate(edge_mask.astype(np.uint8), kernel, iterations=1)

    depth = depth.copy()
    depth[edge_mask > 0] = 0
    return depth


def unproject_depth(depth: np.ndarray, rgb: np.ndarray, intrinsics: np.ndarray, c2w: np.ndarray, downsample: int):
    """Unproject depth to world-space point cloud. Returns (points, colors)."""
    if downsample > 1:
        depth = depth[::downsample, ::downsample]
        rgb = rgb[::downsample, ::downsample]

    h, w = depth.shape
    u, v = np.meshgrid(np.arange(w), np.arange(h))

    if downsample > 1:
        u = u * downsample
        v = v * downsample

    fx, fy, cx, cy = intrinsics
    X = depth * (u - cx) / fx
    Y = depth * (v - cy) / fy
    Z = depth

    # Camera space to world space
    pts_cam = np.stack([X, Y, Z], axis=-1)
    pts_world = pts_cam @ c2w[:3, :3].T + c2w[:3, 3]

    points = pts_world.reshape(-1, 3)
    colors = rgb[:h, :w].reshape(-1, 3)

    # Filter invalid
    depth_flat = depth.flatten()

    # Remove black pixels at edges (from undistortion) by creating an edge mask
    # Only filter black pixels within a border region, not the entire image
    border_width = 20  # Pixels from edge to check (adjust based on undistortion severity)
    edge_mask = np.zeros((h, w), dtype=bool)
    edge_mask[:border_width, :] = True   # Top edge
    edge_mask[-border_width:, :] = True  # Bottom edge
    edge_mask[:, :border_width] = True   # Left edge
    edge_mask[:, -border_width:] = True  # Right edge
    edge_mask_flat = edge_mask.flatten()

    # A pixel is considered black if all RGB channels are below threshold
    black_threshold = 0.01
    is_black = np.all(colors <= black_threshold, axis=1)

    # Only remove black pixels that are in the edge region
    is_edge_black = edge_mask_flat & is_black

    valid = (depth_flat > 0) & np.isfinite(points).all(axis=1) & (~is_edge_black)
    return points[valid], colors[valid]


def main(data_path: Path = Path("/media/shuo/T7/robolab/scripts/processed_clips/test/robodog_01"),
         traj_ids: list[int] = [1], downsample: int = 1, max_frames: int = 200,
         pose_dir: str = "droid_poses", timeline: bool = True):
    """Visualize RGB-D reconstruction with Rerun.

    Args:
        data_path: Path to processed data directory
        traj_ids: Trajectory IDs to visualize
        downsample: Point cloud downsample factor
        max_frames: Maximum frames to load
        pose_dir: Subdirectory containing poses and depth
        timeline: Enable timeline playback
    """
    rr.init("rgbd_reconstruction", spawn=True)
    rr.log("/", rr.ViewCoordinates.RIGHT_HAND_Y_DOWN, static=True)

    palette = [[30, 144, 255], [255, 69, 0], [138, 43, 226], [255, 215, 0],
               [0, 200, 100], [255, 140, 0], [0, 180, 220], [220, 50, 50]]

    for tid in traj_ids:
        try:
            poses, intrinsics, rgb_files, depth_files, timestamps, (h, w) = load_trajectory(data_path, tid, pose_dir)
        except (FileNotFoundError, ValueError) as e:
            print(f"Skip traj {tid}: {e}")
            continue

        n_frames = min(max_frames, len(rgb_files))
        color = palette[tid % len(palette)]

        # Log static camera intrinsics
        fx, fy, cx, cy = intrinsics
        rr.log(f"world/traj_{tid}/camera", rr.Pinhole(resolution=[w, h], focal_length=[fx, fy],
                                                        principal_point=[cx, cy], color=color,
                                                        line_width=0.004), static=True)

        # Log full trajectory path upfront as static
        rr.log(f"world/traj_{tid}/path", rr.LineStrips3D([poses[:n_frames, :3, 3]], colors=[color],
                                                          radii=0.004), static=True)

        for i in tqdm(range(n_frames), desc=f"Traj {tid}"):
            if timeline:
                rr.set_time("frame", sequence=i)
                rr.set_time("timestamp", timestamp=timestamps[i])

            c2w = poses[i]

            # Log camera transform
            rr.log(f"world/traj_{tid}/camera", rr.Transform3D(translation=c2w[:3, 3], mat3x3=c2w[:3, :3]))

            # Log RGB image
            rgb = np.array(Image.open(rgb_files[i]))
            rr.log(f"world/traj_{tid}/camera", rr.Image(rgb))

            # Log depth
            depth = np.load(depth_files[i]).astype(np.float32)
            rr.log(f"world/traj_{tid}/camera/depth", rr.DepthImage(depth))

            # Log point cloud
            depth_clean = clean_depth_edges(depth)
            pts, cols = unproject_depth(depth_clean, rgb / 255.0, intrinsics, c2w, downsample)
            rr.log(f"world/traj_{tid}/points", rr.Points3D(pts, colors=(cols * 255).astype(np.uint8), radii=0.002))

    print(f"\nVisualization complete. Use timeline to navigate frames.")


if __name__ == "__main__":
    tyro.cli(main)
