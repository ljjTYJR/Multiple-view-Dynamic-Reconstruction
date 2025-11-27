import cv2
import torch
import lietorch

from lietorch import SE3
from collections import OrderedDict
from factor_graph import FactorGraph, MultiCameraFactorGraph, CustomFactorGraph
from droid_net import DroidNet
import geom.projective_ops as pops

from functools import partial

if torch.__version__.startswith("2"):
    autocast = partial(torch.autocast, device_type="cuda")
else:
    autocast = torch.cuda.amp.autocast


class PoseTrajectoryFiller:
    """ This class is used to fill in non-keyframe poses """

    def __init__(self, net, video, args, device="cuda"):

        # split net modules
        self.cnet = net.cnet
        self.fnet = net.fnet
        self.update = net.update

        self.count = 0
        self.video = video
        self.device = device

        # mean, std for image normalization
        self.MEAN = torch.as_tensor([0.485, 0.456, 0.406], device=self.device)[:, None, None]
        self.STDV = torch.as_tensor([0.229, 0.224, 0.225], device=self.device)[:, None, None]

        self.model_type = args.model_type if hasattr(args, 'model_type') else "droid"

    @autocast(enabled=True)
    def __feature_encoder(self, image):
        """ features for correlation volume """
        return self.fnet(image)

    def __fill(self, tstamps, images, intrinsics, depth_sens=None):
        """ fill operator """

        tt = torch.as_tensor(tstamps, device="cuda")
        images = torch.stack(images, 0).cuda()
        intrinsics = torch.stack(intrinsics, 0)
        inputs = images[:,:,[2,1,0]].to(self.device) / 255.0
        depth_sens = torch.stack(depth_sens, 0).cuda() if depth_sens is not None and depth_sens[0] is not None else None
        ### linear pose interpolation ###
        N = self.video.counter.value
        M = len(tstamps)

        ts = self.video.tstamp[:N]
        Ps = SE3(self.video.poses[:N])

        t0 = torch.as_tensor([ts[ts<=t].shape[0] - 1 for t in tstamps])
        t1 = torch.where(t0<N-1, t0+1, t0)

        dt = ts[t1] - ts[t0] + 1e-3
        dP = Ps[t1] * Ps[t0].inv()

        v = dP.log() / dt.unsqueeze(-1)
        w = v * (tt - ts[t0]).unsqueeze(-1)
        Gs = SE3.exp(w) * Ps[t0]

        # extract features (no need for context features)
        inputs = inputs.sub_(self.MEAN).div_(self.STDV)
        fmap = self.__feature_encoder(inputs)

        self.video.counter.value += M
        self.video[N:N+M] = (tt, images[:,0], Gs.data, 1, depth_sens, intrinsics / 8.0, fmap)

        graph = FactorGraph(self.video, self.update)
        graph.add_factors(t0.cuda(), torch.arange(N, N+M).cuda())
        graph.add_factors(t1.cuda(), torch.arange(N, N+M).cuda())

        for itr in range(6):
            graph.update(N, N+M, motion_only=True, model_type=self.model_type)

        Gs = SE3(self.video.poses[N:N+M].clone())
        depths = self.video.disps[N:N+M].clone()
        images_opt = self.video.images[N:N+M].clone()
        self.video.counter.value -= M

        return Gs, depths, images_opt

    def __fill_full(self, tstamps, images, intrinsics, poses, depth_sens=None):
        """Fill video buffer with provided poses (no interpolation)."""
        N = len(tstamps)

        tt = torch.as_tensor(tstamps, device="cuda")
        images = torch.stack(images, 0)
        intrinsics = torch.stack(intrinsics, 0)
        Gs = lietorch.cat(poses, 0)
        depth_sens = torch.stack(depth_sens, 0) if depth_sens is not None and depth_sens[0] is not None else None

        # normalize and extract features
        inputs = images[:, :, [2, 1, 0]].to(self.device) / 255.0
        inputs = inputs.sub_(self.MEAN).div_(self.STDV)
        fmap = self.__feature_encoder(inputs)

        self.video.counter.value = N
        self.video[0:N] = (tt, images[:, 0], Gs.data, 1, depth_sens, intrinsics / 8.0, fmap)

    @torch.no_grad()
    def __call__(self, image_stream, full_ba=False):
        """ fill in poses of non-keyframe images """

        # store all camera poses, depths, and images
        tstamp_list = []
        pose_list = []
        depth_list = []
        depth_sens_list = []
        image_list = []
        intrinsics_list = []

        tstamps = []
        images = []
        intrinsics = []
        depth_sens = []


        for (tstamp, image, intrinsic, image_raw_undistorted, depth) in image_stream:
            tstamps.append(tstamp)
            images.append(image)
            intrinsics.append(intrinsic)
            depth_sens.append(depth)

            if len(tstamps) == 16:
                poses, depths, images_opt = self.__fill(tstamps, images, intrinsics, depth_sens)
                pose_list.append(poses)
                depth_list.append(depths)
                # image_list.append(images_opt)
                image_list+=images
                tstamp_list+=tstamps
                intrinsics_list+=intrinsics
                depth_sens_list+=depth_sens

                tstamps, images, intrinsics, depth_sens = [], [], [], []

        if len(tstamps) > 0:
            poses, depths, images_opt = self.__fill(tstamps, images, intrinsics, depth_sens)
            pose_list.append(poses)
            depth_list.append(depths)
            # image_list.append(images_opt)
            image_list+=images
            tstamp_list+=tstamps
            intrinsics_list+=intrinsics
            depth_sens_list+=depth_sens

        if full_ba:
            self.__fill_full(tstamp_list, image_list, intrinsics_list, pose_list, depth_sens_list)
        # stitch pose segments together
        poses_cat = lietorch.cat(pose_list, 0)
        depths_cat = torch.cat(depth_list, 0)
        images_cat = torch.cat(image_list, 0)

        return poses_cat, depths_cat, images_cat


class MultiCameraPoseTrajectoryFiller:
    """Fill in non-keyframe poses for multi-camera system"""

    def __init__(self, net, video, args, device="cuda"):
        # split net modules
        self.cnet = net.cnet
        self.fnet = net.fnet
        self.update = net.update

        self.count = 0
        self.video = video
        self.device = device
        self.n_cameras = video.camera_num
        self.buffer_size = video.buffer_size

        # mean, std for image normalization
        self.MEAN = torch.as_tensor([0.485, 0.456, 0.406], device=self.device)[:, None, None]
        self.STDV = torch.as_tensor([0.229, 0.224, 0.225], device=self.device)[:, None, None]

        self.model_type = args.model_type if hasattr(args, 'model_type') else "droid"

    @autocast(enabled=True)
    def __feature_encoder(self, image):
        """features for correlation volume"""
        return self.fnet(image)

    def __fill_camera(self, cam_id, tstamps, images, intrinsics, depth_sens=None):
        """
        Fill non-keyframe poses for a single camera

        Args:
            cam_id: Camera index
            tstamps: List of timestamps for non-keyframes
            images: List of images
            intrinsics: List of intrinsic parameters
            depth_sens: Optional depth sensor measurements

        Returns:
            Gs: SE3 poses
            depths: Disparity maps
            images_opt: Optimized images
        """
        tt = torch.as_tensor(tstamps, device="cuda")
        images = torch.stack(images, 0).cuda()
        intrinsics = torch.stack(intrinsics, 0)
        inputs = images[:, :, [2, 1, 0]].to(self.device) / 255.0
        depth_sens = torch.stack(depth_sens, 0).cuda() if depth_sens is not None and depth_sens[0] is not None else None

        ### linear pose interpolation ###
        # Get keyframe count for this camera
        N = self.video.counter.value
        M = len(tstamps)

        # Calculate offset for this camera in the buffer
        offset = cam_id * self.buffer_size

        # Get keyframe timestamps and poses for this camera
        ts = self.video.tstamp[offset:offset+N]
        Ps = SE3(self.video.poses[offset:offset+N])

        # Find nearest keyframes for interpolation
        t0 = torch.as_tensor([ts[ts <= t].shape[0] - 1 for t in tstamps])
        t1 = torch.where(t0 < N - 1, t0 + 1, t0)

        # Linear interpolation in SE3 space
        dt = ts[t1] - ts[t0] + 1e-3
        dP = Ps[t1] * Ps[t0].inv()

        v = dP.log() / dt.unsqueeze(-1)
        w = v * (tt - ts[t0]).unsqueeze(-1)
        Gs = SE3.exp(w) * Ps[t0]

        # Extract features
        inputs = inputs.sub_(self.MEAN).div_(self.STDV)
        fmap = self.__feature_encoder(inputs)

        # Temporarily add to video buffer for optimization
        temp_offset = offset + N
        self.video.counter.value += M
        # temporarily get some free space to get frames.
        self.video[temp_offset:temp_offset+M] = (tt, images[:, 0], Gs.data, 1, depth_sens, intrinsics / 8.0, fmap.squeeze(1))

        # Create factor graph and add edges to nearest keyframes
        # TODO
        # This is the single camera factor graph!
        graph = CustomFactorGraph(self.video, self.update)
        graph.add_factors((t0 + offset).cuda(), torch.arange(temp_offset, temp_offset + M).cuda())
        graph.add_factors((t1 + offset).cuda(), torch.arange(temp_offset, temp_offset + M).cuda())

        # Optimize poses (motion only)
        for itr in range(6):
            graph.update(temp_offset, temp_offset + M, motion_only=True, model_type=self.model_type)

        # Extract optimized results
        Gs = SE3(self.video.poses[temp_offset:temp_offset + M].clone())
        depths = self.video.disps[temp_offset:temp_offset + M].clone()
        images_opt = self.video.images[temp_offset:temp_offset + M].clone()

        # Remove temporary frames
        self.video.counter.value -= M

        return Gs, depths, images_opt

    @torch.no_grad()
    def __fill_full(
        self, tstamps, images, intrinsics, Gs, depths, masks=None
    ):
        """Fill video buffer with provided poses (no interpolation)."""
        N = len(tstamps)

        tt = torch.as_tensor(tstamps, device="cuda")
        images = torch.stack(images, 0)
        if depths is not None:
            depths = torch.stack(depths, 0)  # sensor depths

        if masks is not None:
            masks = torch.stack(masks, 0)  # motion mask

        intrinsics = torch.stack(intrinsics, 0)
        inputs = images[:, :, [2, 1, 0]].to(self.device) / 255.0

        # extract features (no need for context features)
        inputs = inputs.sub_(self.MEAN).div_(self.STDV)
        fmap = self.__feature_encoder(inputs)

        self.video.counter.value = N
        # allocate data separately for multi-camera
        self.video[0:N] = (
            tt,
            images[:, 0],
            Gs.data,
            1,
            depths,
            intrinsics / 8.0,
            fmap.squeeze(1) if fmap.dim() > 3 else fmap,
        )

    @torch.no_grad()
    def __call__(self, multi_camera_stream):
        """
        Fill in poses of non-keyframe images for all cameras

        Args:
            multi_camera_stream: Generator yielding (t, images_list, intrinsics_list)
                where images_list and intrinsics_list contain data for all cameras

        Returns:
            Dictionary with per-camera results:
            {
                'camera_0': {'poses': SE3, 'depths': tensor, 'images': tensor},
                'camera_1': {'poses': SE3, 'depths': tensor, 'images': tensor},
                ...
            }
        """
        # Store data per camera
        camera_data = {}
        for cam_id in range(self.n_cameras):
            camera_data[cam_id] = {
                'tstamps': [],
                'images': [],
                'intrinsics': [],
                'depth_sens': [],
                'pose_list': [],
                'depth_list': [],
                'image_list': [],
                'tstamp_list': [],
                'intrinsics_list': [],
            }

        # Process stream and separate by camera
        for (t, images_list, intrinsics_list, depths_list) in multi_camera_stream:
            for cam_id in range(self.n_cameras):
                camera_data[cam_id]['tstamps'].append(t)
                camera_data[cam_id]['images'].append(images_list[cam_id])
                camera_data[cam_id]['intrinsics'].append(intrinsics_list[cam_id])
                camera_data[cam_id]['depth_sens'].append(None)  # No depth sensor for non-keyframes

                # Process in batches of 16
                if len(camera_data[cam_id]['tstamps']) == 16:
                    poses, depths, images_opt = self.__fill_camera(
                        cam_id,
                        camera_data[cam_id]['tstamps'],
                        camera_data[cam_id]['images'],
                        camera_data[cam_id]['intrinsics'],
                        camera_data[cam_id]['depth_sens']
                    )
                    camera_data[cam_id]['pose_list'].append(poses)
                    camera_data[cam_id]['depth_list'].append(depths)
                    camera_data[cam_id]['image_list'] += camera_data[cam_id]['images']
                    camera_data[cam_id]['tstamp_list'] += camera_data[cam_id]['tstamps']
                    camera_data[cam_id]['intrinsics_list'] += camera_data[cam_id]['intrinsics']

                    # Reset batch
                    camera_data[cam_id]['tstamps'] = []
                    camera_data[cam_id]['images'] = []
                    camera_data[cam_id]['intrinsics'] = []
                    camera_data[cam_id]['depth_sens'] = []

        # Process remaining frames for each camera
        for cam_id in range(self.n_cameras):
            if len(camera_data[cam_id]['tstamps']) > 0:
                poses, depths, images_opt = self.__fill_camera(
                    cam_id,
                    camera_data[cam_id]['tstamps'],
                    camera_data[cam_id]['images'],
                    camera_data[cam_id]['intrinsics'],
                    camera_data[cam_id]['depth_sens']
                )
                camera_data[cam_id]['pose_list'].append(poses)
                camera_data[cam_id]['depth_list'].append(depths)
                camera_data[cam_id]['image_list'] += camera_data[cam_id]['images']
                camera_data[cam_id]['tstamp_list'] += camera_data[cam_id]['tstamps']
                camera_data[cam_id]['intrinsics_list'] += camera_data[cam_id]['intrinsics']

        # Concatenate results per camera
        results = {}
        for cam_id in range(self.n_cameras):
            if len(camera_data[cam_id]['pose_list']) > 0:
                poses_cat = lietorch.cat(camera_data[cam_id]['pose_list'], 0)
                depths_cat = torch.cat(camera_data[cam_id]['depth_list'], 0)
                images_cat = torch.cat(camera_data[cam_id]['image_list'], 0)

                results[f'camera_{cam_id}'] = {
                    'poses': poses_cat,
                    'depths': depths_cat,
                    'images': images_cat,
                }
            else:
                # No non-keyframes, return empty results
                results[f'camera_{cam_id}'] = {
                    'poses': None,
                    'depths': None,
                    'images': None,
                }

        # Aggregate all camera data for full bundle adjustment
        all_tstamps = []
        all_images = []
        all_intrinsics = []
        all_poses = []
        all_depths = []

        for cam_id in range(self.n_cameras):
            if len(camera_data[cam_id]['pose_list']) > 0:
                all_tstamps.extend(camera_data[cam_id]['tstamp_list'])
                all_images.extend(camera_data[cam_id]['image_list'])
                all_intrinsics.extend(camera_data[cam_id]['intrinsics_list'])
                all_poses.append(results[f'camera_{cam_id}']['poses'])
                all_depths.extend(results[f'camera_{cam_id}']['depths'])

        if len(all_poses) > 0:
            all_poses_cat = lietorch.cat(all_poses, 0)
            self.__fill_full(all_tstamps, all_images, all_intrinsics, all_poses_cat, depths=all_depths) # The first N frames.
            ix = torch.arange(len(all_tstamps))
            jx = torch.arange(len(all_tstamps))
            ii, jj = torch.meshgrid(ix, jx, indexing='ij') # query all frames with itself camera and other cameras
            ii = ii.reshape(-1)
            jj = jj.reshape(-1)
            d = self.video.distance(ii, jj, beta=0.9).cpu() # average, the pixel displacement.
            # set the distance threshold to 2.0 (rescale back to 8x image)
            # prune repetitive frames, remove self-loops, and filter temporal offsets
            # preserve only diff in [2,4,6,8,10] or diff > len(all_tstamps)/2
            diff = torch.abs(ii - jj)
            single_frames = len(all_tstamps) / self.n_cameras
            # intra-camera pairs
            valid = torch.isin(diff, torch.tensor([4, 6, 8]))
            mask_intra = (d < 1.5) & (ii != jj) & valid
            # inter-camera pairs
            mask_inter = (d < 1.5) & (diff > single_frames)
            print("mask_intra:", mask_intra.sum().item(), "mask_inter:", mask_inter.sum().item())
            mask = mask_intra | mask_inter
            ii = ii[mask]
            jj = jj[mask]


            ii = ii.numpy()
            jj = jj.numpy()


            pairs = {
                'n_cameras': self.n_cameras,
                'ii': ii,
                'jj': jj,
            }
        return results, pairs

