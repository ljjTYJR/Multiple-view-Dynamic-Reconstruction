import torch
import lietorch
import numpy as np
import os
from lietorch import SE3
from factor_graph import FactorGraph, MultiCameraFactorGraph

from cuda_timer import CudaTimer

from pi import PiModel
from droid_slam.geom.ba import StructureBA


ENABLE_TIMING = False

class DroidFrontend:
    def __init__(self, net, video, vis, args):
        self.video = video
        self.update_op = net.update
        self.graph = FactorGraph(
            video, net.update, max_factors=48, upsample=args.upsample
        )

        # local optimization window
        self.t0 = 0
        self.t1 = 0

        # frontent variables
        self.is_initialized = False
        self.count = 0

        self.max_age = 20
        self.iters1 = 3
        self.iters2 = 2

        self.keyframe_removal_index = 3

        self.warmup = args.warmup
        self.beta = args.beta
        self.frontend_nms = args.frontend_nms
        self.keyframe_thresh = args.keyframe_thresh
        self.frontend_window = args.frontend_window
        self.frontend_thresh = args.frontend_thresh
        self.frontend_radius = args.frontend_radius

        self.depth_window = 3

        self.motion_damping = 0.0
        if hasattr(args, "motion_damping"):
            self.motion_damping = args.motion_damping

        self.vis = vis
        self.model_type = args.model_type if hasattr(args, 'model_type') else "droid"

        # Initialization setting - PI model for feedforward initialization
        self.pi = PiModel(None, device='cuda')

    def _init_next_state(self):
        # set pose / depth for next iteration
        self.video.poses[self.t1] = self.video.poses[self.t1 - 1]

        self.video.disps[self.t1] = torch.quantile(
            self.video.disps[self.t1 - 3 : self.t1 - 1], 0.5
        )

        # damped linear velocity model
        if self.motion_damping >= 0:
            poses = SE3(self.video.poses)
            vel = (poses[self.t1 - 1] * poses[self.t1 - 2].inv()).log()
            damped_vel = self.motion_damping * vel
            next_pose = SE3.exp(damped_vel) * poses[self.t1 - 1]
            self.video.poses[self.t1] = next_pose.data

    def _update(self):
        """add edges, perform update"""

        self.count += 1
        self.t1 += 1

        if self.graph.corr is not None:
            self.graph.rm_factors(self.graph.age > self.max_age, store=True)

        self.graph.add_proximity_factors(
            self.t1 - 5,
            max(self.t1 - self.frontend_window, 0),
            rad=self.frontend_radius,
            nms=self.frontend_nms,
            thresh=self.frontend_thresh,
            beta=self.beta,
            remove=True,
        )

        self.video.disps[self.t1 - 1] = torch.where(
            self.video.disps_sens[self.t1 - 1] > 0,
            self.video.disps_sens[self.t1 - 1],
            self.video.disps[self.t1 - 1],
        )

        for itr in range(self.iters1):
            self.graph.update(None, None, use_inactive=True, model_type=self.model_type)

        # set initial pose for next frame
        d = self.video.distance(
            [self.t1 - 4], [self.t1 - 2], beta=self.beta, bidirectional=True
        )

        if d.item() < 2 * self.keyframe_thresh:
            self.graph.rm_keyframe(self.t1 - 3)

            with self.video.get_lock():
                self.video.counter.value -= 1
                self.t1 -= 1

        else:
            for itr in range(self.iters2):
                self.graph.update(None, None, use_inactive=True, model_type=self.model_type)


        # set pose for next itration
        self.video.poses[self.t1] = self.video.poses[self.t1 - 1]
        self.video.disps[self.t1] = torch.quantile(
            self.video.disps[self.t1 - self.depth_window - 1 : self.t1 - 1], 0.7
        )

        # update visualization
        self.video.dirty[self.graph.ii.min() : self.t1] = True

    def _initialize(self, pi_init=True):
        """initialize the SLAM system"""
        self.t0 = 0
        self.t1 = self.video.counter.value
        self.graph.add_neighborhood_factors(self.t0, self.t1, r=3)

        if pi_init:
            # Use PI model for feedforward initialization (similar to multi-camera setting)
            images = self.video.images[: self.t1]

            # Run PI model inference
            pred = self.pi(images, apply_mask=True)
            # c2w -> w2c
            pred_poses = SE3(self.pi.pose_mat_to_tum(pred['camera_poses'])).inv().data
            pred_depths = pred['depth']  # NxH'xW'

            # Align the pred_depths to the prior extracted mono-depth to estimate the scale and shift
            mono_depths = self.video.depths_mono_full[: self.t1]
            scale, shift = self.pi.align_depths(pred_depths, mono_depths)
            self.video.mono_scale = scale
            self.video.mono_shift = shift

            # Initialize poses and depths
            self.video.poses[: self.t1] = pred_poses
            # Initialize the prior estimated depths
            scaled_depths = self.video.mono_shift + self.video.mono_scale * mono_depths
            target_size = (scaled_depths.shape[1] // 8, scaled_depths.shape[2] // 8)
            depth8x = torch.nn.functional.interpolate(scaled_depths[None], target_size, mode="area").squeeze()
            self.video.disps[: self.t1] = 1.0 / depth8x
            self.video.disps_sens[: self.t1] = 1.0 / depth8x

            # Run structure-only BA to refine depths
            rr_iter = 0
            for itr in range(8):
                self.graph.update_structure_only(model_type=self.model_type, prior_depth=True)
                if self.vis:
                    self.vis(True, True, True, True, self.graph, rr_iter)
                    rr_iter += 1

            self.graph.add_proximity_factors(
                0, 0, rad=2, nms=2, thresh=self.frontend_thresh, remove=False
            )

            for itr in range(8):
                self.graph.update_structure_only(model_type=self.model_type, prior_depth=True)
                if self.vis:
                    self.vis(True, True, True, True, self.graph, rr_iter)
                    rr_iter += 1
        else:
            # Default DROID-BA initialization
            for itr in range(10):
                self.graph.update(1, use_inactive=True, motion_only=True, model_type=self.model_type)

            self.graph.add_proximity_factors(
                0, 0, rad=2, nms=2, thresh=self.frontend_thresh, remove=False
            )

            for itr in range(10):
                self.graph.update(1, use_inactive=True, motion_only=True, model_type=self.model_type)

            rr_iter = 0
            for itr in range(10):
                self.graph.update(1, use_inactive=True, model_type=self.model_type)
                if self.vis:
                    self.vis(True, True, True, True, self.graph, rr_iter)
                    rr_iter += 1

        # self.video.normalize()
        self.video.poses[self.t1] = self.video.poses[self.t1 - 1].clone()
        self.video.disps[self.t1] = self.video.disps[self.t1 - 4 : self.t1].mean()

        # initialization complete
        self.is_initialized = True
        self.last_pose = self.video.poses[self.t1 - 1].clone()
        self.last_disp = self.video.disps[self.t1 - 1].clone()
        self.last_time = self.video.tstamp[self.t1 - 1].clone()

        with self.video.get_lock():
            self.video.ready.value = 1
            self.video.dirty[: self.t1] = True

        self.graph.rm_factors(self.graph.ii < self.warmup - 4, store=True)

    def __call__(self):
        """main update"""

        # do initialization
        if not self.is_initialized and self.video.counter.value == self.warmup:
            self._initialize(pi_init=True)
            self._init_next_state()

        # do update
        elif self.is_initialized and self.t1 < self.video.counter.value:
            self._update()
            if self.vis:
                self.vis(True, True, True, True, self.graph, None)
            self._init_next_state()


class MultiCameraFrontend:
    def __init__(self, net, video, vis, args):
        self.video = video
        self.update_op = net.update
        # TODO: when factors are larger?
        self.graph = MultiCameraFactorGraph(
            video, net.update, max_factors=96*2, upsample=args.upsample
        )

        self.t0 = 0
        self.t1 = 0
        self.is_initialized = False
        self.count = 0

        self.max_age = 20 * 2
        self.iters1 = 3
        self.iters2 = 2

        # Adjust warmup frames per camera to keep total warmup frames <= 16
        self.warmup = min(args.warmup, 16 // video.camera_num)
        self.beta = args.beta
        self.frontend_nms = args.frontend_nms
        self.keyframe_thresh = args.keyframe_thresh
        self.frontend_window = args.frontend_window
        self.frontend_thresh = args.frontend_thresh
        self.frontend_radius = args.frontend_radius

        self.vis = vis

        self.motion_damping = 0.0
        if hasattr(args, "motion_damping"):
            self.motion_damping = args.motion_damping

        self.model_type = args.model_type if hasattr(args, 'model_type') else "droid"

        # Initialization setting
        self.pi = PiModel(None, device='cuda')
        self.prior_depth = getattr(args, 'prior_depth', False)

        # Setup output path for edge counts
        if hasattr(args, 'scene_dir') and hasattr(args, 'save_type'):
            import os
            output_dir = os.path.join(args.scene_dir, f"{args.save_type}_poses")
            os.makedirs(output_dir, exist_ok=True)
            self.edge_counts_path = os.path.join(output_dir, "edge_counts.txt")
        else:
            self.edge_counts_path = "edge_counts.txt"
        if os.path.exists(self.edge_counts_path):
            os.remove(self.edge_counts_path)

    def _initialize_multi(self, feedforward_init=False):
        """initialize the multi camera SLAM system"""
        self.t0 = 0
        self.t1 = self.video.counter.value
        self.graph.add_intra_camera_factors(self.t0, self.t1, r=3)
        # ii, jj, target, conf = self.graph.add_synchronized_inter_camera_factors(self.t0, self.t1)
        self.graph.print_edges(save_path=self.edge_counts_path)
        if feedforward_init:
            # Collect images from all cameras: [cam0_images, cam1_images, ..., camN_images]
            images_list = [
                self.video.images[cam_idx * self.video.buffer_size : cam_idx * self.video.buffer_size + self.t1]
                for cam_idx in range(self.video.camera_num)
            ]
            images = torch.cat(images_list, dim=0)

            pred = self.pi(images, apply_mask=True)
            # c2w -> w2c
            pred_poses = SE3(self.pi.pose_mat_to_tum(pred['camera_poses'])).inv().data
            pred_depths = pred['depth'] # NxH'xW'
            # align the pred_depths to the prior extracted mono-depth to estimate the scale and shift.
            if self.prior_depth:
                mono_depths = [
                    self.video.depths_mono_full[cam_idx * self.video.buffer_size : cam_idx * self.video.buffer_size + self.t1]
                    for cam_idx in range(self.video.camera_num)
                ]
                scale, shift, pred_depth_resized = self.pi.align_depths(pred_depths, torch.cat(mono_depths, dim=0))
                self.video.mono_scale = scale
                self.video.mono_shift = shift

            # initialize poses, depths and sensor depths
            for cam_idx in range(self.video.camera_num):
                off_set = cam_idx * self.video.buffer_size
                self.video.poses[off_set : off_set + self.t1] = pred_poses[cam_idx * self.t1 : (cam_idx + 1) * self.t1]
                if self.prior_depth:
                    # initialize the prior estimated depths
                    scaled_depths = self.video.mono_shift + self.video.mono_scale * mono_depths[cam_idx]
                    target_size = (scaled_depths.shape[1] // 8, scaled_depths.shape[2] // 8)
                    depth8x = torch.nn.functional.interpolate(scaled_depths[None], target_size, mode="area").squeeze()
                    pi_depths_cam = pred_depth_resized[cam_idx * self.t1 : (cam_idx + 1) * self.t1]
                    pi_depth8x = torch.nn.functional.interpolate(pi_depths_cam[None], target_size, mode="area").squeeze()
                    # use the predicted depth as the initialization! compared with the mono depth prior
                    self.video.disps[off_set : off_set + self.t1] = 1.0 / depth8x
                    self.video.disps_sens[off_set : off_set + self.t1] = 1.0 / depth8x
                    self.video.depths_mono_full[off_set : off_set + self.t1] = scaled_depths

            # run structure-only BA to refine depths
            for itr in range(8):
                self.graph.update_structure_only(model_type=self.model_type, prior_depth=self.prior_depth)
                if self.vis:
                    self.vis(True, True, True, True, self.graph, itr)
            self.graph.add_proximity_factors(
                0, 0, rad=2, nms=2, thresh=self.frontend_thresh, remove=True
            )
            self.graph.print_edges(save_path=self.edge_counts_path)
            for itr in range(8):
                # self.graph.update(model_type=self.model_type)
                self.graph.update_structure_only(model_type=self.model_type, prior_depth=self.prior_depth)
                if self.vis:
                    self.vis(True, True, True, True, self.graph, itr)
            self.is_initialized = True
            with self.video.get_lock():
                self.video.ready.value = 1
                self.video.dirty[:self.t1] = True # use one flag to control two cameras (synchronized two cameras)

        else:
            """The default DROID-BA initialization"""

            # Initial optimization
            for itr in range(8):
                self.graph.update_init(ii=ii, jj=jj, target=target, conf=conf, model_type=self.model_type)
                if self.vis:
                    self.vis(True, True, True, True, self.graph, itr)

            self.graph.add_proximity_factors(
                0, 0, rad=2, nms=2, thresh=self.frontend_thresh, remove=True
            )

            # Initial optimization
            for itr in range(8):
                self.graph.update_init(ii=ii, jj=jj, target=target, conf=conf, model_type=self.model_type)
                if self.vis:
                    self.vis(True, True, True, True, self.graph, itr+8)

            self.is_initialized = True

            with self.video.get_lock():
                self.video.ready.value = 1
                self.video.dirty[:self.t1] = True

    def _init_next_state_multi(self):
        # set pose / depth for next iteration (for each single camera)
        for cam_idx in range(self.video.camera_num):
            off_set = cam_idx * self.video.buffer_size
            self.video.poses[off_set + self.t1] = self.video.poses[off_set + self.t1 - 1]

            self.video.disps[off_set + self.t1] = torch.quantile(
                self.video.disps[off_set + self.t1 - 3 : off_set + self.t1 - 1], 0.5
            )

            # damped linear velocity model
            if self.motion_damping >= 0:
                poses = SE3(self.video.poses)
                vel = (poses[off_set + self.t1 - 1] * poses[off_set + self.t1 - 2].inv()).log()
                damped_vel = self.motion_damping * vel
                next_pose = SE3.exp(damped_vel) * poses[off_set + self.t1 - 1]
                self.video.poses[off_set + self.t1] = next_pose.data

    def _reinitialize_depth_with_sensor_multi(self, frame_idx):
        """Initialize depth with sensor data if available for all cameras.

        Args:
            frame_idx: Frame index (within single camera buffer) to initialize depth for
        """
        for cam_idx in range(self.video.camera_num):
            offset = cam_idx * self.video.buffer_size
            global_idx = offset + frame_idx
            self.video.disps[global_idx] = torch.where(
                self.video.disps_sens[global_idx] > 0,
                self.video.disps_sens[global_idx],
                self.video.disps[global_idx],
            )

    def _update_multi(self):
        """update dual camera tracking"""
        self.count += 1
        self.t1 += 1

        if self.graph.corr is not None:
            self.graph.rm_factors(self.graph.age > self.max_age, store=True)
        self.graph.add_proximity_factors(
            self.t1 - 5,
            max(self.t1 - self.frontend_window, 0),
            rad=self.frontend_radius,
            nms=self.frontend_nms,
            thresh=self.frontend_thresh,
            beta=self.beta,
            remove=True,
        )
        self.graph.print_edges(save_path=self.edge_counts_path)

        self._reinitialize_depth_with_sensor_multi(self.t1 - 1)

        for itr in range(self.iters1):
            self.graph.update(t0=self.warmup, t1=None, use_inactive=True, model_type=self.model_type, prior_depth=self.prior_depth)

        rm_keyframe = True
        for cam_idx in range(self.video.camera_num):
            offset = cam_idx * self.video.buffer_size
            d = self.video.distance(
                [offset + self.t1 - 4], [offset + self.t1 - 2], beta=self.beta, bidirectional=True
            )

            if d.item() < 2 * self.keyframe_thresh:
                rm_keyframe = rm_keyframe and True
            else:
                rm_keyframe = False
                break
        # only two frames are both close enough, we remove the keyframe
        if rm_keyframe:
            self.graph.rm_keyframe(self.t1 - 3)

            with self.video.get_lock():
                self.video.counter.value -= 1
                self.t1 -= 1
        else:
            for itr in range(self.iters2):
                self.graph.update(t0=self.warmup, t1=None, use_inactive=True, model_type=self.model_type)

        # update visualization
        self.video.dirty[(self.graph.ii.min() % self.video.buffer_size) : self.t1] = True

    def __call__(self):
        """main dual camera update"""
        # do initialization
        if not self.is_initialized and self.video.counter.value == self.warmup:
            self._initialize_multi(feedforward_init=True)
            self._init_next_state_multi()

        elif self.is_initialized and self.t1 < self.video.counter.value:
            self._update_multi()
            if self.vis:
                self.vis(True, True, True, True, self.graph, None)
            self._init_next_state_multi()
