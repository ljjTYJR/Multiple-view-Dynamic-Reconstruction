import cv2
import torch
import lietorch

from collections import OrderedDict
from droid_net import DroidNet

import geom.projective_ops as pops
from modules.corr import CorrBlock

from functools import partial

if torch.__version__.startswith("2"):
    autocast = partial(torch.autocast, device_type="cuda")
else:
    autocast = torch.cuda.amp.autocast


class MotionFilter:
    """ This class is used to filter incoming frames and extract features """

    def __init__(self, net, video, thresh=2.5, device="cuda"):

        # split net modules
        self.cnet = net.cnet
        self.fnet = net.fnet
        self.update = net.update

        self.video = video
        self.thresh = thresh
        self.device = device

        self.count = 0

        # mean, std for image normalization
        self.MEAN = torch.as_tensor([0.485, 0.456, 0.406], device=self.device)[:, None, None]
        self.STDV = torch.as_tensor([0.229, 0.224, 0.225], device=self.device)[:, None, None]

    @autocast(enabled=True)
    def __context_encoder(self, image):
        """ context features """
        net, inp = self.cnet(image).split([128,128], dim=2)
        return net.tanh().squeeze(0), inp.relu().squeeze(0)

    @autocast(enabled=True)
    def __feature_encoder(self, image):
        """ features for correlation volume """
        return self.fnet(image).squeeze(0)

    @autocast(enabled=True)
    @torch.no_grad()
    def track(self, tstamp, image, depth=None, intrinsics=None):
        """ main update operation - run on every frame in video """

        Id = lietorch.SE3.Identity(1,).data.squeeze()
        ht = image.shape[-2] // 8
        wd = image.shape[-1] // 8

        image = image.cuda()

        # normalize images
        inputs = image[None, :, [2,1,0]].to(self.device) / 255.0
        inputs = inputs.sub_(self.MEAN).div_(self.STDV)

        # extract features
        gmap = self.__feature_encoder(inputs)

        ### always add first frame to the depth video ###
        if self.video.counter.value == 0:
            net, inp = self.__context_encoder(inputs[:,[0]])
            self.net, self.inp, self.fmap = net, inp, gmap
            self.video.append(tstamp, image[0], Id, 1.0, depth, intrinsics / 8.0, gmap, net[0,0], inp[0,0])

        ### only add new frame if there is enough motion ###
        else:
            # index correlation volume
            coords0 = pops.coords_grid(ht, wd, device=self.device)[None,None]
            corr = CorrBlock(self.fmap[None,[0]], gmap[None,[0]])(coords0)

            # approximate flow magnitude using 1 update iteration
            _, delta, weight = self.update(self.net[None], self.inp[None], corr)

            # check motion magnitue / add new frame to video
            if delta.norm(dim=-1).mean().item() > self.thresh:
                self.count = 0
                net, inp = self.__context_encoder(inputs[:,[0]])
                self.net, self.inp, self.fmap = net, inp, gmap
                self.video.append(tstamp, image[0], None, None, depth, intrinsics / 8.0, gmap, net[0], inp[0])

            else:
                self.count += 1


class MultiCameraMotionFilter:
    """ Motion filter for dual camera setup - adds frames when either camera has sufficient motion """

    def __init__(self, net, video, thresh=2.5, device="cuda"):

        # split net modules
        self.cnet = net.cnet
        self.fnet = net.fnet
        self.update = net.update

        self.video = video
        self.thresh = thresh
        self.device = device

        self.count = 0

        # mean, std for image normalization
        self.MEAN = torch.as_tensor([0.485, 0.456, 0.406], device=self.device)[:, None, None]
        self.STDV = torch.as_tensor([0.229, 0.224, 0.225], device=self.device)[:, None, None]

        # store features for both cameras
        self.net, self.inp, self.fmap = None, None, None

    @autocast(enabled=True)
    def __context_encoder(self, image):
        """ context features """
        net, inp = self.cnet(image).split([128,128], dim=2)
        return net.tanh().squeeze(0), inp.relu().squeeze(0)

    @autocast(enabled=True)
    def __feature_encoder(self, image):
        """ features for correlation volume """
        return self.fnet(image).squeeze(0)

    @autocast(enabled=True)
    @torch.no_grad()
    def track_multi(self, tstamp, images, intrinsics, depths=None):
        """
        Main update operation for multi cameras - run on every synchronized frame set

        Args:
            tstamp: timestamp for this frame set
            images: list of images, one per camera [image1, image2, ..., imageN]
            intrinsics: list of intrinsics, one per camera [K1, K2, ..., KN]
        """
        num_cameras = len(images)
        Id = lietorch.SE3.Identity(1,).data.squeeze()

        # Get image dimensions from first camera
        ht = images[0].shape[-2] // 8
        wd = images[0].shape[-1] // 8

        # Move all images to GPU and normalize
        image_tensors = [img.cuda() for img in images]
        normalized_inputs = []

        for img in image_tensors:
            # BGR -> RGB normalization
            inp = img[None, :, [2,1,0]].to(self.device) / 255.0
            inp = inp.sub_(self.MEAN).div_(self.STDV)
            normalized_inputs.append(inp)

        # Extract features for all cameras
        gmaps = [self.__feature_encoder(inp) for inp in normalized_inputs]

        ### always add first frame set to the depth video ###
        if self.video.counter.value == 0:
            # Initialize storage for all cameras
            if not hasattr(self, 'nets') or self.nets is None:
                self.nets = [None] * num_cameras
                self.inps = [None] * num_cameras
                self.fmaps = [None] * num_cameras

            # Encode context for all cameras
            for i in range(num_cameras):
                net, inp = self.__context_encoder(normalized_inputs[i][:,[0]])
                self.nets[i] = net
                self.inps[i] = inp
                self.fmaps[i] = gmaps[i]

            # Append data for all cameras
            poses = [Id] * num_cameras

            if depths is not None and any(d is not None for d in depths):
                depths = [d + 1e-8 if d is not None else None for d in depths]
                disps = [1.0] * num_cameras
            else:
                depths = None
                disps = [1.0] * num_cameras

            scaled_intrinsics = [intr / 8.0 for intr in intrinsics]
            self.video.append_cameras(tstamp, [img[0] for img in image_tensors], scaled_intrinsics,
                                     poses=poses, disps=disps, depths=depths,
                                     fmaps=gmaps, nets=[net[0,0] for net in self.nets],
                                     inps=[inp[0,0] for inp in self.inps])

        ### only add new frame set if there is enough motion in any camera ###
        else:
            coords0 = pops.coords_grid(ht, wd, device=self.device)[None,None]

            # Check motion for all cameras
            motions = []
            for i in range(num_cameras):
                corr = CorrBlock(self.fmaps[i][None,[0]], gmaps[i][None,[0]])(coords0)
                _, delta, weight = self.update(self.nets[i][None], self.inps[i][None], corr)
                motion = delta.norm(dim=-1).mean().item()
                motions.append(motion)

            # Add frame set if any camera has sufficient motion
            if any(motion > self.thresh for motion in motions):
                self.count = 0

                # Update context for all cameras
                for i in range(num_cameras):
                    net, inp = self.__context_encoder(normalized_inputs[i][:,[0]])
                    self.nets[i] = net
                    self.inps[i] = inp
                    self.fmaps[i] = gmaps[i]

                if depths is not None:
                    if self.video.mono_scale is not None:
                        depths = [self.video.mono_scale * d + self.video.mono_shift for d in depths]
                    else:
                        print("initialization, frame #{}: mono_scale is None".format(self.video.counter.value))

                # Append data for all cameras
                scaled_intrinsics = [intr / 8.0 for intr in intrinsics]
                self.video.append_cameras(tstamp, [img[0] for img in image_tensors], scaled_intrinsics, depths=depths,
                                         fmaps=gmaps, nets=[net[0] for net in self.nets],
                                         inps=[inp[0] for inp in self.inps])

            else:
                self.count += 1
