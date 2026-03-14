"""Visualize estimated RGB-D data with DROID poses and DUSter depth."""

import time
from pathlib import Path

import numpy as np
import tyro
from scipy.spatial.transform import Rotation
from tqdm.auto import tqdm

import cv2
import viser
import viser.transforms as tf


class PreprocessedDataLoader:
    """Load estimated RGB-D data from directory structure."""

    def __init__(self, data_dir: Path, traj_id: int = 1, pose_dir: str = "droid_poses"):
        print(f"Loading data: {data_dir} (traj {traj_id})")
        self.data_dir = Path(data_dir)
        self.traj_id = traj_id

        traj_file = self.data_dir / pose_dir / f"cam{traj_id:02d}_poses.txt"
        print(f"Loading trajectory file: {traj_file}")
        intrinsics_file = self.data_dir / "intrinsics" / f"cam{traj_id:02d}_intrinsics.txt"
        rgb_dir = self.data_dir / f"cam{traj_id:02d}"
        print(f"Loading rgb directory: {rgb_dir}")
        depth_dir = self.data_dir / pose_dir / f"cam{traj_id:02d}_depth"
        print(f"Loading depth directory: {depth_dir}")

        if not traj_file.exists() or not intrinsics_file.exists():
            raise FileNotFoundError(f"Missing trajectory or intrinsic file for traj {traj_id} in {data_dir}")
        if not rgb_dir.exists() or not depth_dir.exists():
            raise FileNotFoundError(f"Missing rgb or depth directory for traj {traj_id} in {data_dir}")

        # Load trajectory (TUM format: timestamp tx ty tz qx qy qz qw)
        traj_data = np.loadtxt(traj_file, comments='#')

        self.timestamps = traj_data[:, 0]
        positions = traj_data[:, 1:4]
        quaternions = traj_data[:, 4:8]

        # Build c2w matrices (quaternions in x,y,z,w order)
        n_frames = len(positions)
        self.cam_c2w = np.zeros((n_frames, 4, 4), dtype=np.float32)
        self.cam_c2w[:, :3, :3] = Rotation.from_quat(quaternions).as_matrix()
        self.cam_c2w[:, :3, 3] = positions
        self.cam_c2w[:, 3, 3] = 1.0

        # Load intrinsics (fx fy cx cy)
        fx, fy, cx, cy = np.loadtxt(intrinsics_file)
        self.K = np.array([[fx, 0, cx], [0, fy, cy], [0, 0, 1]], dtype=np.float32)

        self.rgb_files = sorted(list(rgb_dir.glob("*.png")) + list(rgb_dir.glob("*.jpg")))
        self.depth_files = sorted(depth_dir.glob("*.npy"))

        if not self.rgb_files or not self.depth_files:
            raise FileNotFoundError(f"No RGB or depth files found in {data_dir}")
        if len(self.rgb_files) != len(self.depth_files):
            print(f"Warning: {len(self.rgb_files)} RGB != {len(self.depth_files)} depth files")
        if len(self.rgb_files) != len(self.cam_c2w):
            raise ValueError(f"Frame mismatch: {len(self.rgb_files)} RGB, {len(self.cam_c2w)} poses")

        from PIL import Image
        self._width, self._height = Image.open(self.rgb_files[0]).size

        print(f"  {len(self.rgb_files)} frames, {self._height}x{self._width}")
        print(f"  Intrinsics: fx={fx:.1f}, fy={fy:.1f}, cx={cx:.1f}, cy={cy:.1f}")

    @property
    def num_frames(self):
        return len(self.rgb_files)

    @property
    def height(self):
        return self._height

    @property
    def width(self):
        return self._width

    def get_points(self, index: int, downsample: int = 1):
        """Get world-space point cloud for frame."""
        from PIL import Image

        rgb = np.array(Image.open(self.rgb_files[index]), dtype=np.float32) / 255.0
        depth = np.load(self.depth_files[index]).astype(np.float32)

        # Clean depth by removing unstable edge pixels (distractors at object boundaries)
        # Step 1: Detect depth edges using gradient
        grad_x = cv2.Sobel(depth, cv2.CV_32F, 1, 0, ksize=3)
        grad_y = cv2.Sobel(depth, cv2.CV_32F, 0, 1, ksize=3)
        depth_gradient = np.sqrt(grad_x**2 + grad_y**2)

        # Step 2: Find pixels with large depth gradients (potential object edges)
        edge_threshold = 0.5  # Adjust based on depth scale (higher = more aggressive cleaning)
        edge_mask = depth_gradient > edge_threshold

        # Step 3: Dilate edge mask to remove nearby unstable pixels
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
        edge_mask_dilated = cv2.dilate(edge_mask.astype(np.uint8), kernel, iterations=1)

        # Step 4: Set edge distractor pixels to 0
        depth[edge_mask_dilated > 0] = 0

        # Step 5: Optional - apply mild bilateral filter to remaining depth for smoothness
        # depth = cv2.bilateralFilter(depth, d=5, sigmaColor=0.2, sigmaSpace=5.0)

        if downsample > 1:
            rgb = rgb[::downsample, ::downsample]
            depth = depth[::downsample, ::downsample]

        h, w = depth.shape
        u, v = np.meshgrid(np.arange(w), np.arange(h))

        if downsample > 1:
            u *= downsample
            v *= downsample

        # Unproject to camera space
        fx, fy, cx, cy = self.K[0, 0], self.K[1, 1], self.K[0, 2], self.K[1, 2]
        X = depth * (u - cx) / fx
        Y = depth * (v - cy) / fy
        Z = depth

        # Transform to world space
        c2w = self.cam_c2w[index]
        pts_cam = np.stack([X, Y, Z], axis=-1)
        pts_world = pts_cam @ c2w[:3, :3].T + c2w[:3, 3]

        points = pts_world.reshape(-1, 3)
        colors = rgb.reshape(-1, 3)

        # Filter invalid points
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

    def get_rgb(self, index: int, downsample: int = 1):
        """Get RGB image for frustum."""
        from PIL import Image
        rgb = np.array(Image.open(self.rgb_files[index]), dtype=np.float32) / 255.0
        return rgb[::downsample, ::downsample] if downsample > 1 else rgb


class ReconstructionViewer:
    """Interactive viewer for RGB-D reconstruction."""

    def __init__(self, data_path: Path, traj_ids: list[int] = [1], downsample: int = 1,
                 max_frames: int = 300, port: int = 8080, share: bool = False, pose_dir: str = "droid_poses",
                 show_cameras: bool = True, show_trajectory: bool = True):
        # Load all requested trajectories
        self.loaders = {}
        self.num_frames = float('inf')
        for tid in traj_ids:
            try:
                loader = PreprocessedDataLoader(data_path, tid, pose_dir)
                self.loaders[tid] = loader
                self.num_frames = min(self.num_frames, loader.num_frames)
            except FileNotFoundError as e:
                print(f"Warning: Could not load traj {tid}: {e}")

        if not self.loaders:
            raise ValueError("No valid trajectories loaded")

        self.traj_ids = list(self.loaders.keys())
        self.num_frames = min(max_frames, int(self.num_frames))
        self.downsample = downsample
        self._init_show_cameras = show_cameras
        self._init_show_trajectory = show_trajectory

        self.server = viser.ViserServer(port=port)
        self.server.scene.set_up_direction('-y')
        if share:
            self.server.request_share_url()

        # Store nodes per trajectory: {traj_id: [frame_nodes, point_nodes, camera_nodes]}
        self.traj_frame_nodes = {tid: [] for tid in self.traj_ids}
        self.traj_point_nodes = {tid: [] for tid in self.traj_ids}
        self.traj_camera_nodes = {tid: [] for tid in self.traj_ids}
        self.traj_path_nodes = {}  # {traj_id: spline_node}

        self._setup_gui()
        self._load_frames()

    def _setup_gui(self):
        """Setup GUI controls."""
        reset_up = self.server.gui.add_button("Reset up direction")

        @reset_up.on_click
        def _(event: viser.GuiEvent):
            if event.client:
                event.client.camera.up_direction = tf.SO3(event.client.camera.wxyz) @ np.array([0., -1., 0.])

        btn_4d = self.server.gui.add_button("4D (Current Frame Only)")
        btn_3d = self.server.gui.add_button("3D (All Frames)")
        self.fourd = False

        @btn_4d.on_click
        def _(_):
            self.fourd = True

        @btn_3d.on_click
        def _(_):
            self.fourd = False

        # Trajectory visibility controls
        if len(self.traj_ids) > 1:
            with self.server.gui.add_folder("Trajectories"):
                self.traj_checkboxes = {}
                for tid in self.traj_ids:
                    checkbox = self.server.gui.add_checkbox(f"Show Traj {tid}", True)
                    self.traj_checkboxes[tid] = checkbox

                    @checkbox.on_update
                    def _update_traj_visibility(tid=tid):
                        visible = self.traj_checkboxes[tid].value
                        for node in self.traj_frame_nodes[tid]:
                            node.visible = visible and (node.visible if self.fourd else True)

                # Quick toggle buttons
                btn_all = self.server.gui.add_button("Show All")
                btn_none = self.server.gui.add_button("Hide All")

                @btn_all.on_click
                def _(_):
                    for tid in self.traj_ids:
                        self.traj_checkboxes[tid].value = True

                @btn_none.on_click
                def _(_):
                    for tid in self.traj_ids:
                        self.traj_checkboxes[tid].value = False

        with self.server.gui.add_folder("Playback"):
            self.timestep = self.server.gui.add_slider("Frame", min=0, max=self.num_frames - 1, step=1,
                                                        initial_value=0, disabled=True)
            self.btn_next = self.server.gui.add_button("Next", disabled=True)
            self.btn_prev = self.server.gui.add_button("Prev", disabled=True)
            self.playing = self.server.gui.add_checkbox("Playing", True)
            self.fps = self.server.gui.add_slider("FPS", min=1, max=60, step=0.1, initial_value=10)
            fps_opts = self.server.gui.add_button_group("FPS", ("10", "20", "30", "60"))

        with self.server.gui.add_folder("Visualization"):
            self.point_size = self.server.gui.add_slider("Point Size", min=0.0001, max=0.01,
                                                          step=0.0001, initial_value=0.002)
            self.show_cameras = self.server.gui.add_checkbox("Show Cameras", self._init_show_cameras)
            self.camera_size = self.server.gui.add_slider("Camera Size", min=0.01, max=0.5,
                                                           step=0.01, initial_value=0.05)
            self.show_trajectory = self.server.gui.add_checkbox("Show Trajectory Path", self._init_show_trajectory)
            self.trajectory_line_width = self.server.gui.add_slider("Trajectory Width", min=1.0, max=10.0,
                                                                     step=0.5, initial_value=3.0)
            self.downsample_slider = self.server.gui.add_slider("Downsample", min=1, max=20,
                                                                 step=1, initial_value=self.downsample)

        @self.btn_next.on_click
        def _(_):
            self.timestep.value = (self.timestep.value + 1) % self.num_frames

        @self.btn_prev.on_click
        def _(_):
            self.timestep.value = (self.timestep.value - 1) % self.num_frames

        @self.playing.on_update
        def _(_):
            self.timestep.disabled = self.playing.value
            self.btn_next.disabled = self.playing.value
            self.btn_prev.disabled = self.playing.value

        @fps_opts.on_click
        def _(_):
            self.fps.value = int(fps_opts.value)

        @self.point_size.on_update
        def _(_):
            for tid in self.traj_ids:
                for node in self.traj_point_nodes[tid]:
                    node.point_size = self.point_size.value

        @self.show_cameras.on_update
        def _(_):
            for tid in self.traj_ids:
                for node in self.traj_camera_nodes[tid]:
                    node.visible = self.show_cameras.value

        @self.camera_size.on_update
        def _(_):
            for tid in self.traj_ids:
                for node in self.traj_camera_nodes[tid]:
                    node.scale = self.camera_size.value

        @self.show_trajectory.on_update
        def _(_):
            for tid in self.traj_ids:
                if tid in self.traj_path_nodes:
                    self.traj_path_nodes[tid].visible = self.show_trajectory.value

        @self.trajectory_line_width.on_update
        def _(_):
            for tid in self.traj_ids:
                if tid in self.traj_path_nodes:
                    self.traj_path_nodes[tid].line_width = self.trajectory_line_width.value

        @self.downsample_slider.on_update
        def _(_):
            new_val = int(self.downsample_slider.value)
            if new_val != self.downsample:
                self.downsample = new_val
                self._reload_points()

        prev_frame = self.timestep.value

        @self.timestep.on_update
        def _(_):
            nonlocal prev_frame
            curr = self.timestep.value
            with self.server.atomic():
                for tid in self.traj_ids:
                    if len(self.traj_ids) > 1 and not self.traj_checkboxes[tid].value:
                        continue
                    self.traj_frame_nodes[tid][curr].visible = True
                    self.traj_frame_nodes[tid][prev_frame].visible = False
            prev_frame = curr

    def _load_frames(self):
        """Load frames into scene."""
        print("Loading frames...")
        self.server.scene.add_frame("/frames", show_axes=False)

        # Define different colors for different trajectories
        traj_colors = {
            1: (30, 144, 255),   # Dodger Blue
            2: (255, 69, 0),     # Orange Red
            3: (138, 43, 226),   # Blue Violet
            4: (255, 215, 0),    # Gold
        }

        for tid in self.traj_ids:
            loader = self.loaders[tid]
            color = traj_colors.get(tid, (100, 100, 100))

            print(f"Loading trajectory {tid}...")
            fov = 2 * np.arctan2(loader.height / 2, loader.K[0, 0])
            aspect = loader.width / loader.height

            for i in tqdm(range(self.num_frames), desc=f"Traj {tid}"):
                frame = self.server.scene.add_frame(f"/frames/traj{tid}_t{i}", show_axes=False)
                self.traj_frame_nodes[tid].append(frame)

                pts, colors = loader.get_points(i, self.downsample)
                pc = self.server.scene.add_point_cloud(
                    f"/frames/traj{tid}_t{i}/pc", points=pts, colors=colors,
                    point_size=self.point_size.value, point_shape="rounded")
                self.traj_point_nodes[tid].append(pc)

                c2w = loader.cam_c2w[i]
                cam = self.server.scene.add_camera_frustum(
                    f"/frames/traj{tid}_t{i}/cam", fov=fov, aspect=aspect,
                    scale=self.camera_size.value, image=loader.get_rgb(i, self.downsample),
                    wxyz=tf.SO3.from_matrix(c2w[:3, :3]).wxyz, position=c2w[:3, 3], color=color)
                cam.visible = self._init_show_cameras
                self.traj_camera_nodes[tid].append(cam)

                axes = self.server.scene.add_frame(f"/frames/traj{tid}_t{i}/cam/axes",
                                                   axes_length=0.05, axes_radius=0.005)
                axes.visible = self._init_show_cameras

            # Initially show only first frame
            for i, frame in enumerate(self.traj_frame_nodes[tid]):
                frame.visible = (i == self.timestep.value)

            # Add trajectory path visualization
            trajectory_positions = loader.cam_c2w[:self.num_frames, :3, 3]
            path_node = self.server.scene.add_spline_catmull_rom(
                f"/trajectory_path_{tid}", positions=trajectory_positions,
                color=color, line_width=self.trajectory_line_width.value, segments=max(20, len(trajectory_positions)))
            path_node.visible = self._init_show_trajectory
            self.traj_path_nodes[tid] = path_node

        print(f"Loaded {len(self.traj_ids)} trajectories, {self.num_frames} frames each")

    def _reload_points(self):
        """Reload point clouds with new downsample."""
        print(f"Reloading (downsample={self.downsample})...")
        for tid in self.traj_ids:
            loader = self.loaders[tid]
            for i in tqdm(range(self.num_frames), desc=f"Reloading traj {tid}"):
                pts, colors = loader.get_points(i, self.downsample)
                self.traj_point_nodes[tid][i].points = pts
                self.traj_point_nodes[tid][i].colors = colors

    def run(self):
        """Run visualization loop."""
        print("\nReady! Open URL in browser. Press Ctrl+C to exit.\n")

        while True:
            if self.playing.value:
                self.timestep.value = (self.timestep.value + 1) % self.num_frames

            curr = self.timestep.value
            for tid in self.traj_ids:
                # Check if trajectory should be visible
                traj_visible = True
                if len(self.traj_ids) > 1:
                    traj_visible = self.traj_checkboxes[tid].value

                if traj_visible:
                    for i, frame in enumerate(self.traj_frame_nodes[tid]):
                        frame.visible = (i <= curr) if not self.fourd else (i == curr)

                    # Update point sizes
                    self.traj_point_nodes[tid][curr].point_size = self.point_size.value
                    self.traj_point_nodes[tid][(curr + 1) % self.num_frames].point_size = self.point_size.value

            time.sleep(1.0 / self.fps.value)


def main(data_path: Path = Path("/media/shuo/T7/robolab/scripts/processed_clips/test/robodog_01"),
         traj_ids: list[int] = [1], downsample: int = 2, max_frames: int = 100,
         port: int = 8081, share: bool = False, pose_dir: str = "droid_poses",
         show_cameras: bool = True, show_trajectory: bool = True):
    """Visualize estimated RGB-D data.

    Args:
        data_path: Path to processed data directory
        traj_ids: List of trajectory IDs to visualize (e.g., [1], [2], or [1, 2])
        downsample: Downsample factor for point clouds
        max_frames: Maximum number of frames to load
        port: Port for viser server
        share: Whether to request share URL
        pose_dir: Subdirectory name containing poses and depth (default: droid_poses)
        show_cameras: Whether to show camera frustums initially
        show_trajectory: Whether to show trajectory path initially
    """
    viewer = ReconstructionViewer(data_path, traj_ids, downsample, max_frames, port, share, pose_dir,
                                  show_cameras, show_trajectory)
    viewer.run()


if __name__ == "__main__":
    tyro.cli(main)
