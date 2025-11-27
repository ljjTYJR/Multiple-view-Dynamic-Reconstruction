import torch
import lietorch
import numpy as np

from droid_net import DroidNet
from megasam_net import MegasamNet
from depth_video import DepthVideo, MultiCameraDepthVideo
from motion_filter import MotionFilter, MultiCameraMotionFilter
from factor_graph import MultiCameraFactorGraph
from droid_frontend import DroidFrontend, MultiCameraFrontend
from droid_backend import DroidBackend, MultiCameraBackend
from trajectory_filler import PoseTrajectoryFiller, MultiCameraPoseTrajectoryFiller

from collections import OrderedDict
from torch.multiprocessing import Process


class Droid:
    def __init__(self, args):
        super(Droid, self).__init__()
        self.load_weights(args.weights, args.model_type)
        self.args = args

        # Check if dual camera mode
        self.n_cameras = getattr(args, 'n_cameras', 1)

        if self.n_cameras > 1:
            # Dual camera setup
            self.video = MultiCameraDepthVideo(args.image_size, args.buffer, camera_num=self.n_cameras)

            # Rerun visualization
            if args.rr_vis:
                print("Using Rerun Visualizer")
                from rerun_visualizer import RerunVisualizer
                self.vis = RerunVisualizer(self.video)
            else:
                self.vis = None

            # Dual camera motion filter
            self.filterx = MultiCameraMotionFilter(self.net, self.video, thresh=args.filter_thresh)

            # Dual camera frontend
            self.frontend = MultiCameraFrontend(self.net, self.video, self.vis, self.args)

            # Multi-camera backend
            self.backend = MultiCameraBackend(self.net, self.video, self.vis, self.args)

            # Multi-camera trajectory filler for non-keyframes
            self.traj_filler = MultiCameraPoseTrajectoryFiller(self.net, self.video, self.args)

        else:
            # Original single camera setup
            self.video = DepthVideo(args.image_size, args.buffer, stereo=args.stereo)

            # Rerun visualization
            if args.rr_vis:
                print("Using Rerun Visualizer")
                from rerun_visualizer import RerunVisualizer
                self.vis = RerunVisualizer(self.video)
            else:
                self.vis = None

            # filter incoming frames so that there is enough motion
            self.filterx = MotionFilter(self.net, self.video, thresh=args.filter_thresh)

            # frontend process
            self.frontend = DroidFrontend(self.net, self.video, self.vis, self.args)

            # backend process
            self.backend = DroidBackend(self.net, self.video, self.vis, self.args)

            # post processor - fill in poses for non-keyframes
            self.traj_filler = PoseTrajectoryFiller(self.net, self.video, self.args)


    def load_weights(self, weights, model_type="droid"):
        """ load trained model weights """

        print(weights)
        self.net = DroidNet() if model_type == "droid" else MegasamNet()
        state_dict = OrderedDict([
            (k.replace("module.", ""), v) for (k, v) in torch.load(weights).items()])

        state_dict["update.weight.2.weight"] = state_dict["update.weight.2.weight"][:2]
        state_dict["update.weight.2.bias"] = state_dict["update.weight.2.bias"][:2]
        state_dict["update.delta.2.weight"] = state_dict["update.delta.2.weight"][:2]
        state_dict["update.delta.2.bias"] = state_dict["update.delta.2.bias"][:2]

        self.net.load_state_dict(state_dict)
        self.net.to("cuda:0").eval()

    def track(self, tstamp, image, depth=None, intrinsics=None):
        """ main thread - update map """

        with torch.no_grad():
            # check there is enough motion
            self.filterx.track(tstamp, image, depth, intrinsics)

            # local bundle adjustment
            self.frontend()

    def terminate(self, stream=None, full_ba=False):
        """ terminate the visualization process, return poses [t, q] """

        del self.frontend

        torch.cuda.empty_cache()
        print("backend optimization")
        print("#" * 32)
        self.backend(7)

        torch.cuda.empty_cache()
        print("#" * 32)
        self.backend(12)

        camera_trajectory, all_depths, all_images = self.traj_filler(stream, full_ba=full_ba)

        # run global Bundle adjustment witl all frames
        if full_ba:
            del self.traj_filler
            torch.cuda.empty_cache()
            print("global BA optimization")
            print("#" * 32)
            self.backend(15)
            camera_trajectory = lietorch.SE3(self.video.poses[: self.video.counter.value])
        return camera_trajectory.inv().data.cpu().numpy(), all_depths, all_images

    def track_multi(self, tstamp, images, intrinsics, depths=None):
        """ main thread - update map for dual cameras"""

        with torch.no_grad():
            # Check motion for both cameras and add frames if either has sufficient motion
            self.filterx.track_multi(tstamp, images, intrinsics, depths)

            # Use multi camera frontend for tracking
            self.frontend()

    def terminate_multi(self, stream=None):
        """
        Terminate multi camera tracking, return poses and depths for all cameras.

        For multi-camera setup, we extract data from the video buffer where:
        - Camera 0: indices [0, buffer_size)
        - Camera 1: indices [buffer_size, 2*buffer_size)
        - Camera N: indices [N*buffer_size, (N+1)*buffer_size)

        Args:
            stream: Optional multi-camera image stream for filling non-keyframes
                   Generator yielding (t, images_list, intrinsics_list)

        Returns:
            Dictionary with per-camera data:
            {
                'camera_0': {'poses': ndarray, 'depths': ndarray, 'images': ndarray},
                'camera_1': {'poses': ndarray, 'depths': ndarray, 'images': ndarray},
                ...
            }
        """
        del self.frontend
        torch.cuda.empty_cache()

        # Run backend optimization (similar to single-camera)
        print("Multi-camera backend optimization")
        print("#" * 32)
        # self.backend(7, normalize=False)

        torch.cuda.empty_cache()
        print("#" * 32)
        # self.backend(12, normalize=False)

        # Get number of cameras and frames
        n_cameras = self.video.camera_num
        buffer_size = self.video.buffer_size
        t = self.video.counter.value

        # Fill in non-keyframe poses if stream is provided
        print("Filling non-keyframe poses for multi-camera system")
        all_results, pairs = self.traj_filler(stream)

        # todo: make full ba for all frames.

        # extract all camera trajectories in c2w
        output = {}
        for cam_id in range(n_cameras):
            cam_key = f'camera_{cam_id}'

            # Get trajectory from filled non-keyframes (if available)
            if all_results[cam_key]['poses'] is not None:
                camera_trajectory = all_results[cam_key]['poses']
                all_depths = all_results[cam_key]['depths']
                all_images = all_results[cam_key]['images']
            else:
                # No non-keyframes filled, extract from video buffer
                offset = cam_id * buffer_size
                camera_trajectory = lietorch.SE3(self.video.poses[offset:offset + t])
                all_depths = self.video.disps[offset:offset + t]
                all_images = self.video.images[offset:offset + t]

            # Convert to c2w (world to camera inverse)
            output[cam_key] = {
                'poses': camera_trajectory.inv().data.cpu().numpy(),
                'depths': all_depths.cpu().numpy() if torch.is_tensor(all_depths) else all_depths,
                'images': all_images.cpu().numpy() if torch.is_tensor(all_images) else all_images,
            }

        return output, pairs


