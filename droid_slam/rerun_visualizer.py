import numpy as np
import torch
import droid_backends
from lietorch import SE3
import rerun as rr
import cv2

class RerunVisualizer:
    def __init__(self, video, application_id="droid_slam_visualizer"):
        self.video = video
        # add graph to visualize connections
        self.cam_num = self.video.camera_num if hasattr(self.video, 'camera_num') else 1
        self.buffer_size = self.video.buffer_size if hasattr(self.video, 'buffer_size') else 0

        try:
            rr.init(application_id, spawn=True)
            # rr.set_time_sequence("frame", 0)
            rr.set_time("frame", sequence=0)
        except Exception as e:
            print(f"Failed to initialize Rerun: {e}")
            raise

        # Single camera labels
        self.point_label = 'world/points'
        self.path_label = 'world/camera_path'
        self.camera_label = 'world/camera'
        self.image_label = 'world/image'
        self.depth_label = 'world/depth' # the re-projected point cloud

        self.filter_thresh = 0.05

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        self.close()
        return False

    def close(self):
        """Close the Rerun session."""
        try:
            rr.disconnect()
        except Exception:
            pass

    def __call__(self, point: bool, path: bool, camera: bool, image: bool, graph=None, frame_n: int = None):
        """Visualize SLAM data using Rerun.

        Args:
            point: Whether to visualize 3D points
            path: Whether to visualize camera trajectory
            camera: Whether to visualize current camera pose
            image: Whether to visualize current image
            frame_n: Optional frame number for time sequence
        """
        t0 = 0
        t1 = self.video.counter.value

        # Set time sequence for this frame
        current_frame = frame_n if frame_n is not None else t1-1
        rr.set_time("frame", sequence=current_frame)

        if graph:
            self._visualize_edges(graph)

        self._visualize(point, path, camera, image, t0, t1)

    def _visualize(self, point: bool, path: bool, camera: bool, image: bool, t0: int, t1: int):
        """Visualize SLAM data collecting data from each camera"""

        # Collect data from all cameras
        all_points = []
        all_colors = []
        all_translations = []
        all_rotations = []

        for cam_id in range(self.cam_num):
            cam_t0 = cam_id * self.buffer_size + t0
            cam_t1 = cam_id * self.buffer_size + t1
            dirty_index = torch.arange(cam_t0, cam_t1).cuda().long()

            poses = torch.index_select(self.video.poses, 0, dirty_index)
            disps = torch.index_select(self.video.disps, 0, dirty_index)

            if point:
                # Project 3D points from depth maps
                points = droid_backends.iproj(SE3(poses).inv().data, disps, self.video.intrinsics[0]).cpu()

                # Get corresponding colors from images
                images_original = torch.index_select(self.video.images, 0, dirty_index).cpu()
                images = images_original[:, [2, 1, 0], 3::8, 3::8].permute(0, 2, 3, 1) / 255.0
                points = points.reshape(-1, 3)
                colors = images.reshape(-1, 3)

                # visualize the re-projected point cloud of the latest frame
                pose_latest = poses[-1].clone()[None]
                disp_latest = disps[-1].clone()[None]
                points_latest = droid_backends.iproj(SE3(pose_latest).inv().data, disp_latest, self.video.intrinsics[0]).cpu()
                images_latest = images_original[-1, [2, 1, 0], 3::8, 3::8].permute(1, 2, 0) / 255.0
                colors_latest = images_latest.reshape(-1, 3)
                rr.log(f"{self.depth_label}/camera_{cam_id}", rr.Points3D(points_latest, colors=colors_latest))

                # Filter outlier points using depth consistency
                thresh = self.filter_thresh * torch.ones_like(disps.mean(dim=[1, 2]))
                count = droid_backends.depth_filter(
                    self.video.poses, self.video.disps, self.video.intrinsics[0], dirty_index, thresh)
                count = count.cpu()
                disps = disps.cpu()
                masks = ((count >= 2) & (disps > .5 * disps.mean(dim=[1, 2], keepdim=True))).reshape(-1)
                points = points[masks]
                colors = colors[masks]

                all_points.append(points)
                all_colors.append(colors)

            # Convert poses to numpy for visualization
            poses = SE3(poses).inv().data.cpu().numpy()
            translations = poses[:, :3]
            rotations = poses[:, 3:]

            all_translations.append(translations)
            all_rotations.append(rotations)

        # Log combined data from all cameras
        if point and all_points:
            combined_points = torch.cat(all_points, dim=0)
            combined_colors = torch.cat(all_colors, dim=0)
            rr.log(self.point_label, rr.Points3D(combined_points, colors=combined_colors))

        if path and all_translations:
            # Log trajectory for each camera with different colors
            colors = [[0, 255, 0], [255, 255, 0], [0, 0, 255], [255, 0, 0], [0, 255, 255], [255, 0, 255]]
            for cam_id, translations in enumerate(all_translations):
                if len(translations) > 0:
                    color = colors[cam_id % len(colors)]
                    rr.log(f"{self.path_label}/camera_{cam_id}", rr.LineStrips3D(
                        [translations], colors=[color], radii=0.001
                    ))

        if camera and all_translations:
            # Log current pose for each camera with pinhole visualization
            for cam_id, (translations, rotations) in enumerate(zip(all_translations, all_rotations)):
                if len(translations) > 0:
                    # Log transform
                    rr.log(f"{self.camera_label}/camera_{cam_id}", rr.Transform3D(
                        translation=translations[-1],
                        rotation=rr.Quaternion(xyzw=rotations[-1])
                    ))

                    # Log pinhole camera with intrinsics
                    intrinsics = self.video.intrinsics[0].cpu().numpy()  # [fx, fy, cx, cy]
                    image_width = self.video.images.shape[3] // 8 if hasattr(self.video, 'images') else 640
                    image_height = self.video.images.shape[2] // 8 if hasattr(self.video, 'images') else 480

                    rr.log(f"{self.camera_label}/camera_{cam_id}", rr.Pinhole(
                        resolution=[image_width, image_height],
                        focal_length=[intrinsics[0], intrinsics[1]],
                        principal_point=[intrinsics[2], intrinsics[3]]
                    ))

                    # Log image to the camera
                    if self.video.counter.value > 0:
                        frame_idx = self.video.counter.value - 1 + cam_id * self.buffer_size
                        if frame_idx < len(self.video.images):
                            image_current = self.video.images[frame_idx].cpu().numpy()
                            image_current = np.transpose(image_current, (1, 2, 0))
                            image_current = cv2.cvtColor(image_current, cv2.COLOR_RGB2BGR)
                            if image_current.dtype != np.uint8:
                                image_current = (image_current * 255).astype(np.uint8)
                            image_current = cv2.resize(image_current, (image_width, image_height))
                            rr.log(f"{self.camera_label}/camera_{cam_id}", rr.Image(image_current))

        if image and self.video.counter.value > 0:
            # Log current image from each camera
            for cam_id in range(self.cam_num):
                frame_idx = self.video.counter.value - 1 + cam_id * self.buffer_size
                if frame_idx < len(self.video.images):
                    image_current = self.video.images[frame_idx].cpu().numpy()
                    image_current = np.transpose(image_current, (1, 2, 0))
                    image_current = cv2.cvtColor(image_current, cv2.COLOR_RGB2BGR)
                    # Convert from RGB to uint8 if needed
                    if image_current.dtype != np.uint8:
                        image_current = (image_current * 255).astype(np.uint8)
                    rr.log(f"{self.image_label}/camera_{cam_id}", rr.Image(image_current))

    def _visualize_edges(self, graph):
        """Visualize feature tracking edges across frames - intra_edges (cyan) and inter_edges (magenta)"""
        try:
            intra_edges, inter_edges = graph.get_edges()
        except Exception as e:
            print(f"Failed to get edges from graph: {e}")
            return

        if not intra_edges and not inter_edges:
            return

        # Get camera poses for all frames
        poses_data = SE3(self.video.poses).inv().data.cpu().numpy()

        def prune_and_create_lines(edges, poses_data):
            """Prune repeated edges and create line strips"""
            seen_edges = set()
            lines = []
            for edge in edges:
                idx_i, idx_j = edge
                normalized_edge = (min(idx_i, idx_j), max(idx_i, idx_j))
                if normalized_edge not in seen_edges:
                    seen_edges.add(normalized_edge)
                    if idx_i < len(poses_data) and idx_j < len(poses_data):
                        pos_i = poses_data[idx_i, :3]
                        pos_j = poses_data[idx_j, :3]
                        lines.append([pos_i, pos_j])
            return lines

        # Visualize intra_edges in cyan
        if intra_edges:
            intra_lines = prune_and_create_lines(intra_edges, poses_data)
            if intra_lines:
                rr.log("world/edges/intra", rr.LineStrips3D(
                    intra_lines,
                    colors=[[0, 255, 255]] * len(intra_lines),  # Cyan for intra-camera edges
                    radii=[0.0005] * len(intra_lines)
                ))

        # Visualize inter_edges in magenta
        if inter_edges:
            inter_lines = prune_and_create_lines(inter_edges, poses_data)
            if inter_lines:
                rr.log("world/edges/inter", rr.LineStrips3D(
                    inter_lines,
                    colors=[[255, 0, 255]] * len(inter_lines),  # Magenta for inter-camera edges
                    radii=[0.0005] * len(inter_lines)
                ))