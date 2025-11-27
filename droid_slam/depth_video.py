import numpy as np
import torch
import lietorch
import droid_backends

from torch.multiprocessing import Process, Queue, Lock, Value
from collections import OrderedDict

from droid_net import cvx_upsample
import geom.projective_ops as pops
from geom.ba import StructureBA, StructureBAWithPrior, BA, MultiCamBACompact

class DepthVideo:
    def __init__(self, image_size=[480, 640], buffer=1024, stereo=False, device="cuda:0"):

        # current keyframe count
        self.counter = Value('i', 0)
        self.ready = Value('i', 0)
        self.ht = ht = image_size[0]
        self.wd = wd = image_size[1]

        ### state attributes ###
        self.tstamp = torch.zeros(buffer, device=device, dtype=torch.float).share_memory_()
        self.images = torch.zeros(buffer, 3, ht, wd, device=device, dtype=torch.uint8)
        self.dirty = torch.zeros(buffer, device=device, dtype=torch.bool).share_memory_()
        self.red = torch.zeros(buffer, device=device, dtype=torch.bool).share_memory_()
        self.poses = torch.zeros(buffer, 7, device=device, dtype=torch.float).share_memory_()
        self.disps = torch.ones(buffer, ht//8, wd//8, device=device, dtype=torch.float).share_memory_()
        self.disps_sens = torch.zeros(buffer, ht//8, wd//8, device=device, dtype=torch.float).share_memory_()
        self.disps_up = torch.zeros(buffer, ht, wd, device=device, dtype=torch.float).share_memory_()
        self.intrinsics = torch.zeros(buffer, 4, device=device, dtype=torch.float).share_memory_()
        # the undistorted images with full resolution

        self.stereo = stereo
        c = 1 if not self.stereo else 2

        ### feature attributes ###
        self.fmaps = torch.zeros(buffer, c, 128, ht//8, wd//8, dtype=torch.half, device=device).share_memory_()
        self.nets = torch.zeros(buffer, 128, ht//8, wd//8, dtype=torch.half, device=device).share_memory_()
        self.inps = torch.zeros(buffer, 128, ht//8, wd//8, dtype=torch.half, device=device).share_memory_()

        # initialize poses to identity transformation
        self.poses[:] = torch.as_tensor([0, 0, 0, 0, 0, 0, 1], dtype=torch.float, device=device)

    def to(self, device="cuda"):
        self.tstamp = self.tstamp.to(device=device)
        self.images = self.images.to(device=device)
        self.dirty = self.dirty.to(device=device)
        self.red = self.red.to(device=device)
        self.poses = self.poses.to(device=device)
        self.disps = self.disps.to(device=device)
        self.disps_sens = self.disps_sens.to(device=device)
        self.disps_up = self.disps_up.to(device=device)
        self.intrinsics = self.intrinsics.to(device=device)

        self.fmaps = self.fmaps.to(device=device)
        self.nets = self.nets.to(device=device)
        self.inps = self.inps.to(device=device)

        return self

    def __del__(self):
        # delete all tensors
        del self.tstamp
        del self.images
        del self.dirty
        del self.red
        del self.poses
        del self.disps
        del self.disps_sens
        del self.disps_up
        del self.intrinsics
        del self.fmaps
        del self.nets
        del self.inps

    def get_lock(self):
        return self.counter.get_lock()

    def __item_setter(self, index, item):
        if isinstance(index, int) and index >= self.counter.value:
            self.counter.value = index + 1

        elif isinstance(index, torch.Tensor) and index.max().item() > self.counter.value:
            self.counter.value = index.max().item() + 1

        # self.dirty[index] = True
        self.tstamp[index] = item[0]
        self.images[index] = item[1]

        if item[2] is not None:
            self.poses[index] = item[2]

        if item[3] is not None:
            self.disps[index] = item[3]

        if item[4] is not None:
            # Normalize depth to 4D tensor (B, C, H, W) for interpolation
            depth = item[4]
            if depth.ndim == 3:
                depth = depth[None]  # Add batch dimension
            elif depth.ndim == 2:
                depth = depth[None, None]  # Add batch and channel dimensions
            else:
                raise ValueError(f"Depth tensor must be 2D or 3D, got shape {depth.shape}")

            # Downsample depth to 1/8 resolution using area interpolation
            target_size = (item[1].shape[-2] // 8, item[1].shape[-1] // 8)
            depth_8x = torch.nn.functional.interpolate(depth, target_size, mode="area").squeeze()

            # Convert depth to disparity (1/depth), handling invalid depths
            self.disps[index] = torch.where(depth_8x > 0, 1.0 / depth_8x, 1e-3)
            self.disps_sens[index] = torch.where(depth_8x > 0, 1.0 / depth_8x, 0.0)

        if item[5] is not None:
            self.intrinsics[index] = item[5]

        if len(item) > 6:
            self.fmaps[index] = item[6]

        if len(item) > 7:
            self.nets[index] = item[7]

        if len(item) > 8:
            self.inps[index] = item[8]

    def __setitem__(self, index, item):
        with self.get_lock():
            self.__item_setter(index, item)

    def __getitem__(self, index):
        """ index the depth video """

        with self.get_lock():
            # support negative indexing
            if isinstance(index, int) and index < 0:
                index = self.counter.value + index

            item = (
                self.poses[index],
                self.disps[index],
                self.intrinsics[index],
                self.fmaps[index],
                self.nets[index],
                self.inps[index])

        return item

    def append(self, *item):
        with self.get_lock():
            self.__item_setter(self.counter.value, item)


    ### geometric operations ###

    @staticmethod
    def format_indicies(ii, jj):
        """ to device, long, {-1} """

        if not isinstance(ii, torch.Tensor):
            ii = torch.as_tensor(ii)

        if not isinstance(jj, torch.Tensor):
            jj = torch.as_tensor(jj)

        ii = ii.to(device="cuda", dtype=torch.long).reshape(-1)
        jj = jj.to(device="cuda", dtype=torch.long).reshape(-1)

        return ii, jj

    def upsample(self, ix, mask):
        """ upsample disparity """

        disps_up = cvx_upsample(self.disps[ix].unsqueeze(-1), mask)
        self.disps_up[ix] = disps_up.squeeze()

    def normalize(self):
        """ normalize depth and poses """

        with self.get_lock():
            s = self.disps[:self.counter.value].mean()
            self.disps[:self.counter.value] /= s
            self.poses[:self.counter.value,:3] *= s
            self.dirty[:self.counter.value] = True


    def reproject(self, ii, jj):
        """ project points from ii -> jj """
        ii, jj = DepthVideo.format_indicies(ii, jj)
        Gs = lietorch.SE3(self.poses[None])

        coords, valid_mask = \
            pops.projective_transform(Gs, self.disps[None], self.intrinsics[None], ii, jj)

        return coords, valid_mask

    def distance(self, ii=None, jj=None, beta=0.3, bidirectional=True):
        """ frame distance metric """

        return_matrix = False
        if ii is None:
            return_matrix = True
            N = self.counter.value
            ii, jj = torch.meshgrid(torch.arange(N), torch.arange(N), indexing="ij")

        ii, jj = DepthVideo.format_indicies(ii, jj)

        if bidirectional:

            # poses = self.poses[:self.counter.value].clone()

            d1 = droid_backends.frame_distance(
                self.poses, self.disps, self.intrinsics[0], ii, jj, beta)

            d2 = droid_backends.frame_distance(
                self.poses, self.disps, self.intrinsics[0], jj, ii, beta)

            d = .5 * (d1 + d2)

        else:
            d = droid_backends.frame_distance(
                self.poses, self.disps, self.intrinsics[0], ii, jj, beta)

        if return_matrix:
            return d.reshape(N, N)

        return d

    def ba(self, target, weight, eta, ii, jj, t0=1, t1=None, itrs=2, lm=1e-4, ep=0.1, motion_only=False, use_mono=True, cuda=True):
        """ dense bundle adjustment (DBA) """

        with self.get_lock():

            # [t0, t1] window of bundle adjustment optimization
            if t1 is None:
                t1 = max(ii.max().item(), jj.max().item()) + 1
            disps_sens = self.disps_sens if use_mono else (self.disps_sens * 0.0)
            if cuda:
                # much faster
                droid_backends.ba(self.poses, self.disps, self.intrinsics[0], disps_sens,
                    target, weight, eta, ii, jj, t0, t1, itrs, lm, ep, motion_only)
            else:
                target = target.permute(0,2,3,1)
                weight = weight.permute(0,2,3,1)
                # NOTE: in the training, there is the batch size.
                poses, depths = BA(target[None], weight[None], eta, lietorch.SE3(self.poses)[None], self.disps[None], self.intrinsics[None], ii, jj, fixedp=1, rig=1)
                # poses, depths = efficient_BA(target[None], weight[None], eta, lietorch.SE3(self.poses)[None], self.disps[None], self.intrinsics[None], ii, jj, fixedp=1, rig=1)
                poses = poses.vec().reshape(-1, 7)
                depths = depths.squeeze(0)
                self.poses[:] = poses
                self.disps[:] = depths
            self.disps.clamp_(min=0.001)

    def structure_only_ba(self, target, weight, eta, ii, jj, t0=None, itrs=2):
        """ structure only bundle adjustment (SBA) """
        t0 = t0
        with self.get_lock():
            disps = StructureBA(target[None], weight[None], eta[None], lietorch.SE3(self.poses)[None], self.disps[None], self.intrinsics[None], ii, jj, t0)

            self.disps[:self.counter.value] = disps[0, :self.counter.value]

class MultiCameraDepthVideo:
    def __init__(self, image_size=[480, 640], buffer=1024, camera_num=2, device="cuda:0"):
        """DepthVideo for multiple independent cameras with separate trajectories"""

        # Shared counter for synchronized frames
        self.counter = Value('i', 0)
        self.ready = Value('i', 0)
        self.ht = ht = image_size[0]
        self.wd = wd = image_size[1]

        self.camera_num = camera_num
        self.buffer_size = buffer

        self.tstamp = torch.zeros(buffer * camera_num, device=device, dtype=torch.float).share_memory_()
        self.images = torch.zeros(buffer * camera_num, 3, ht, wd, device=device, dtype=torch.uint8)
        self.poses = torch.zeros(buffer * camera_num, 7, device=device, dtype=torch.float).share_memory_() # w2c
        self.intrinsics = torch.zeros(buffer * camera_num, 4, device=device, dtype=torch.float).share_memory_()

        # Camera depth attributes
        self.disps = torch.ones(buffer * camera_num, ht//8, wd//8, device=device, dtype=torch.float).share_memory_()
        self.disps_sens = torch.zeros(buffer * camera_num, ht//8, wd//8, device=device, dtype=torch.float).share_memory_()
            ## the read prior-mono-depth from the prediction network; note it is the depth instead of disparity
        self.depths_mono_full = torch.zeros(buffer * camera_num, ht, wd, device=device, dtype=torch.float).share_memory_()
        self.mono_scale = None # un-initialized scale.
        self.mono_shift = None

        # Shared state attributes (for synchronization)
        self.dirty = torch.zeros(buffer * camera_num, device=device, dtype=torch.bool).share_memory_()
        self.red = torch.zeros(buffer * camera_num, device=device, dtype=torch.bool).share_memory_()

        # Feature attributes for both cameras
        self.fmaps = torch.zeros(buffer * camera_num, 128, ht//8, wd//8, dtype=torch.half, device=device).share_memory_()
        self.nets = torch.zeros(buffer * camera_num, 128, ht//8, wd//8, dtype=torch.half, device=device).share_memory_()
        self.inps = torch.zeros(buffer * camera_num, 128, ht//8, wd//8, dtype=torch.half, device=device).share_memory_()


        # Initialize poses to identity
        self.poses[:] = torch.as_tensor([0, 0, 0, 0, 0, 0, 1], dtype=torch.float, device=device)


    def get_lock(self):
        return self.counter.get_lock()

    def __setitem__(self, index, item):
        with self.get_lock():
            self.__item_setter(index, item)

    def __item_setter(self, index, item):
        if isinstance(index, int) and index >= self.counter.value:
            self.counter.value = index + 1

        elif isinstance(index, torch.Tensor) and index.max().item() > self.counter.value:
            self.counter.value = index.max().item() + 1

        # self.dirty[index] = True
        self.tstamp[index] = item[0]
        self.images[index] = item[1]

        if item[2] is not None:
            self.poses[index] = item[2]

        if item[3] is not None:
            self.disps[index] = item[3]

        if item[4] is not None:
            # Normalize depth to 4D tensor (B, C, H, W) for interpolation
            depth = item[4]
            if depth.ndim == 3:
                depth = depth[None]  # Add batch dimension
            elif depth.ndim == 2:
                depth = depth[None, None]  # Add batch and channel dimensions
            else:
                raise ValueError(f"Depth tensor must be 2D or 3D, got shape {depth.shape}")

            # Downsample depth to 1/8 resolution using area interpolation
            target_size = (item[1].shape[-2] // 8, item[1].shape[-1] // 8)
            depth_8x = torch.nn.functional.interpolate(depth, target_size, mode="area").squeeze()

            # Convert depth to disparity (1/depth), handling invalid depths
            self.disps[index] = torch.where(depth_8x > 0, 1.0 / depth_8x, 1e-3)
            self.disps_sens[index] = torch.where(depth_8x > 0, 1.0 / depth_8x, 0.0)

        if item[5] is not None:
            self.intrinsics[index] = item[5]

        if len(item) > 6:
            self.fmaps[index] = item[6]

        if len(item) > 7:
            self.nets[index] = item[7]

        if len(item) > 8:
            self.inps[index] = item[8]

    def append_cameras(self, tstamp, images, intrinsics, poses=None, disps=None, depths=None,
                      fmaps=None, nets=None, inps=None):
        num_cameras = len(images)
        with self.get_lock():
            idx = self.counter.value
            self.counter.value = idx + 1

            # Store data for each camera at idx + camera_id * buffer_size
            for cam_id in range(num_cameras):
                storage_idx = idx + cam_id * self.buffer_size

                self.tstamp[storage_idx] = tstamp
                self.images[storage_idx] = images[cam_id]

                if intrinsics is not None and intrinsics[cam_id] is not None:
                    self.intrinsics[storage_idx] = intrinsics[cam_id]
                if poses is not None and poses[cam_id] is not None:
                    self.poses[storage_idx] = poses[cam_id]
                if disps is not None and disps[cam_id] is not None:
                    self.disps[storage_idx] = disps[cam_id]
                if depths is not None and depths[cam_id] is not None:
                    target_size = (depths[cam_id].shape[-2] // 8, depths[cam_id].shape[-1] // 8)
                    depth_8x = torch.nn.functional.interpolate(depths[cam_id][None][None], target_size, mode="area").squeeze()
                    self.disps_sens[storage_idx] = torch.where(depth_8x > 0, 1.0/depth_8x, depth_8x)
                    self.depths_mono_full[storage_idx] = depths[cam_id].cuda()
                if fmaps is not None and fmaps[cam_id] is not None:
                    self.fmaps[storage_idx] = fmaps[cam_id]
                if nets is not None and nets[cam_id] is not None:
                    self.nets[storage_idx] = nets[cam_id]
                if inps is not None and inps[cam_id] is not None:
                    self.inps[storage_idx] = inps[cam_id]

    def __getitem__(self, index):
        """Get data for both cameras at given index"""
        raise NotImplementedError("Use get_camera_data(camera_id, index) instead.")

    def upsample_camera(self, camera_id, ix, mask):
        """Upsample disparity for specific camera"""
        raise NotImplementedError("Use upsample(camera_id, ix, mask) instead.")

    def normalize_camera(self, camera_id):
        """Normalize depth and poses for specific camera"""
        raise NotImplementedError("Use normalize(camera_id) instead.")

    def get_camera_data(self, camera_id, index):
        """Get data for specific camera"""
        raise NotImplementedError("Implement get_camera_data(camera_id, index) method.")

    def reproject(self, ii, jj):
        """ project points from ii -> jj """
        ii, jj = DepthVideo.format_indicies(ii, jj)
        Gs = lietorch.SE3(self.poses[None])

        coords, valid_mask = \
            pops.projective_transform(Gs, self.disps[None], self.intrinsics[None], ii, jj)

        return coords, valid_mask

    def reproject_cross_camera(self, ii_c1, jj_c2):
        """Project points from camera1 frames to camera2 frames"""
        raise NotImplementedError("Implement reproject_cross_camera(ii_c1, jj_c2) method.")

    def distance(self, ii=None, jj=None, beta=0.3, bidirectional=True):
        """ frame distance metric """

        return_matrix = False
        if ii is None:
            return_matrix = True
            N = self.counter.value
            ii, jj = torch.meshgrid(torch.arange(N), torch.arange(N), indexing="ij")

        ii, jj = DepthVideo.format_indicies(ii, jj)

        if bidirectional:

            # poses = self.poses[:self.counter.value].clone()
            # d1 = droid_backends.frame_distance(
            #     poses, self.disps, self.intrinsics[0], ii, jj, beta)

            # d2 = droid_backends.frame_distance(
            #     poses, self.disps, self.intrinsics[0], jj, ii, beta)

            d1 = droid_backends.frame_distance(
                self.poses, self.disps, self.intrinsics[0], ii, jj, beta)

            d2 = droid_backends.frame_distance(
                self.poses, self.disps, self.intrinsics[0], jj, ii, beta)

            d = .5 * (d1 + d2)

        else:
            d = droid_backends.frame_distance(
                self.poses, self.disps, self.intrinsics[0], ii, jj, beta)

        if return_matrix:
            return d.reshape(N, N)

        return d

    def ba(self, target, weight, eta, ii, jj, t0=1, t1=None, itrs=2, lm=1e-4, ep=0.1, motion_only=False,
           cuda=False, prior_depth=False):
        """Dense bundle adjustment for specific camera"""

        with self.get_lock():

            ii_0 = ii[ii < self.buffer_size]; jj_0 = jj[jj < self.buffer_size]
            t0_0 = t0
            t0_1 = max(ii_0.max().item(), jj_0.max().item()) + 1

            ii_1 = ii[ii >= self.buffer_size]; jj_1 = jj[jj >= self.buffer_size]

            # cuda implementation
            if cuda:
                raise NotImplementedError("CUDA backend for MultiCamBA not implemented yet.")
                droid_backends.ba_multi_cam(self.poses, self.disps, self.intrinsics[0], self.disps_sens,
                    target, weight, eta, ii, jj, t0_0, t0_1, itrs, lm, ep, motion_only, self.camera_num, self.buffer_size)
            else:
                target = target.permute(0,2,3,1)
                weight = weight.permute(0,2,3,1)
                if prior_depth:
                    prior_disps = self.disps_sens[None]
                else:
                    prior_disps = None
                poses, depths = MultiCamBACompact(target[None], weight[None], eta, lietorch.SE3(self.poses)[None], self.disps[None], self.intrinsics[None], ii, jj,
                                            t0_0, t0_1, self.camera_num, self.buffer_size, prior_disps=prior_disps)
                poses = poses.vec().reshape(-1, 7)
                depths = depths.squeeze(0)
                self.poses[:] = poses
                self.disps[:] = depths

            self.disps.clamp_(min=0.001)

    # bundle adjustment for the single camera.
    def single_ba(self, target, weight, eta, ii, jj, t0=1, t1=None, itrs=2, lm=1e-4, ep=0.1, motion_only=False, use_mono=True, cuda=True):
        """ dense bundle adjustment (DBA) """

        with self.get_lock():

            # [t0, t1] window of bundle adjustment optimization
            if t1 is None:
                t1 = max(ii.max().item(), jj.max().item()) + 1
            disps_sens = self.disps_sens if use_mono else (self.disps_sens * 0.0)
            if cuda:
                # much faster
                droid_backends.ba(self.poses, self.disps, self.intrinsics[0], disps_sens,
                    target, weight, eta, ii, jj, t0, t1, itrs, lm, ep, motion_only)
            else:
                target = target.permute(0,2,3,1)
                weight = weight.permute(0,2,3,1)
                # NOTE: in the training, there is the batch size.
                poses, depths = BA(target[None], weight[None], eta, lietorch.SE3(self.poses)[None], self.disps[None], self.intrinsics[None], ii, jj, fixedp=1, rig=1)
                # poses, depths = efficient_BA(target[None], weight[None], eta, lietorch.SE3(self.poses)[None], self.disps[None], self.intrinsics[None], ii, jj, fixedp=1, rig=1)
                poses = poses.vec().reshape(-1, 7)
                depths = depths.squeeze(0)
                self.poses[:] = poses
                self.disps[:] = depths
            self.disps.clamp_(min=0.001)

    def structure_only_ba(self, target, weight, eta, ii, jj, t0=None, itrs=2):
        """ structure only bundle adjustment (SBA) """
        t0 = t0
        with self.get_lock():
            disps = StructureBA(target[None], weight[None], eta[None], lietorch.SE3(self.poses)[None], self.disps[None], self.intrinsics[None], ii, jj, t0)

            for cam in range(self.camera_num):
                start_idx = cam * self.buffer_size
                end_idx = start_idx + self.buffer_size
                self.disps[start_idx:end_idx][:self.counter.value] = disps[0, start_idx:end_idx][:self.counter.value]

    def structure_only_ba_prior_depth(self, target, weight, eta, ii, jj, t0=0, itrs=2):
        """ structure only bundle adjustment (SBA) """
        with self.get_lock():
            disps = StructureBAWithPrior(target[None], weight[None], eta[None], lietorch.SE3(self.poses)[None], self.disps[None], self.intrinsics[None],
                                          ii, jj, prior_disps=self.disps_sens[None],t0=t0)

            for cam in range(self.camera_num):
                start_idx = cam * self.buffer_size
                end_idx = start_idx + self.buffer_size
                self.disps[start_idx:end_idx][:self.counter.value] = disps[0, start_idx:end_idx][:self.counter.value]

