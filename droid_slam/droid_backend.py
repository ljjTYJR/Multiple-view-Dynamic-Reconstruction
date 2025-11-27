import torch
import lietorch
import numpy as np

from lietorch import SE3
from factor_graph import FactorGraph, MultiCameraFactorGraph


class DroidBackend:
    def __init__(self, net, video, vis, args):
        self.video = video
        self.update_op = net.update
        self.vis = vis

        # global optimization window
        self.t0 = 0
        self.t1 = 0

        self.upsample = args.upsample
        self.beta = args.beta
        self.backend_thresh = args.backend_thresh
        self.backend_radius = args.backend_radius
        self.backend_nms = args.backend_nms

        self.model_type = args.model_type if hasattr(args, 'model_type') else "droid"

    @torch.no_grad()
    def __call__(self, steps=12, normalize=True):
        """ main update """

        t = self.video.counter.value
        if normalize:
            if not self.video.stereo and not torch.any(self.video.disps_sens):
                self.video.normalize()

        graph = FactorGraph(self.video, self.update_op, corr_impl="alt", max_factors=16*t, upsample=self.upsample)

        graph.add_proximity_factors(rad=self.backend_radius,
                                    nms=self.backend_nms,
                                    thresh=self.backend_thresh,
                                    beta=self.beta)

        graph.update_lowmem(steps=steps, model_type=self.model_type, use_mono=False)
        graph.clear_edges()
        self.video.dirty[:t] = True
        if self.vis:
            print("Backend visualization")
            self.vis(True, True, True, True, t+1)

class DroidAsyncBackend:
    def __init__(self, net, video, args, max_age = 7):
        self.video = video
        self.update_op = net.update
        self.max_age = max_age

        # global optimization window
        self.t0 = 0
        self.t1 = 0

        self.upsample = args.upsample
        self.beta = args.beta
        self.backend_thresh = args.backend_thresh
        self.backend_radius = args.backend_radius
        self.backend_nms = args.backend_nms

        self.graph = FactorGraph(
            self.video,
            self.update_op,
            corr_impl="alt",
            max_factors=-1,
            upsample=self.upsample,
        )

    @torch.no_grad()
    def __call__(self, steps=12, normalize=True):
        """main update"""
        t = self.video.counter.value
        if normalize:
            if not self.video.stereo and not torch.any(self.video.disps_sens):
                self.video.normalize()

        self.graph.add_proximity_factors(
            rad=self.backend_radius,
            nms=self.backend_nms,
            thresh=self.backend_thresh,
            beta=self.beta,
        )

        self.graph.update_lowmem(steps=steps, use_inactive=True)
        self.graph.rm_factors(self.graph.age > self.max_age, store=True)

        self.video.dirty[:t] = True
        if self.vis:
            print("Backend visualization")
            self.vis(True, True, True, True, t+1)
        else:
            print(f"Backend visualization not available at frame {t}")


class MultiCameraBackend:
    """Backend optimizer for multi-camera SLAM system"""

    def __init__(self, net, video, vis, args):
        self.video = video
        self.update_op = net.update
        self.vis = vis

        # global optimization window
        self.t0 = 0
        self.t1 = 0

        self.upsample = args.upsample
        self.beta = args.beta
        self.backend_thresh = args.backend_thresh
        self.backend_radius = args.backend_radius
        self.backend_nms = args.backend_nms

        self.model_type = args.model_type if hasattr(args, 'model_type') else "droid"
        self.n_cameras = video.camera_num

    @torch.no_grad()
    def __call__(self, steps=12, normalize=True):
        """
        Main backend update for multi-camera system

        Args:
            steps: Number of optimization iterations
            normalize: Whether to normalize depth and poses
        """
        t = self.video.counter.value

        # Normalize depth and poses for each camera if needed
        if normalize:
            # For multi-camera, we don't normalize since cameras may have different scales
            # Each camera's trajectory is independent
            pass

        # Create multi-camera factor graph
        graph = MultiCameraFactorGraph(
            self.video,
            self.update_op,
            corr_impl="alt",
            max_factors=192,
            upsample=self.upsample
        )

        # Add proximity factors (both intra-camera and inter-camera)
        graph.add_proximity_factors(
            rad=self.backend_radius,
            nms=self.backend_nms,
            thresh=self.backend_thresh,
            beta=self.beta
        )

        # Print edge statistics
        print(f"Backend optimization with {len(graph.ii)} edges")
        graph.print_edges(cross_camera=False)

        # Perform bundle adjustment
        for itr in range(steps):
            graph.update_lowmem(steps=steps, use_inactive=True, model_type=self.model_type)

        # Clear edges after optimization
        # Note: MultiCameraFactorGraph doesn't have clear_edges, so we delete the graph
        del graph

        # Mark all frames as dirty for visualization update
        for cam_idx in range(self.n_cameras):
            offset = cam_idx * self.video.buffer_size
            self.video.dirty[offset:offset+t] = True

        if self.vis:
            print("Backend visualization")
            self.vis(True, True, True, True, t+1)
